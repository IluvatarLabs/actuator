"""AHC v1 — the host adapter, preflight, and the control-point barrier.

This module is the kernel facade a host talks
to: :class:`ActuatorSession`. Everything the AHC calls load-bearing lives in one
method, :meth:`ActuatorSession.control_point`:

1. **Readback before decide.** The frame's ``knobs`` are what the *plant* has, and
   they overwrite the kernel's idea of the knob before any law runs. That single
   line is what makes shadow mode honest: a shadowed controller's write never
   persists, so its anti-windup runs against the un-actuated value.
2. **Decimation.** Each controller's :class:`~actuator.contract.events.CadenceGate`
   decides whether this tick reaches it; the ones it does not reach are declared
   dormant to the graph, so their laws do not run at all.
3. **Decide once.** The graph ticks exactly once, on the decision rank.
4. **Stage.** Every write goes through the ``KnobSpec`` pipeline and every verb
   through anti-chatter; mode decides whether the result is applied or only
   recorded. Nothing has touched the plant yet.
5. **Broadcast.** The staged package crosses the ``broadcast`` hook — the identity
   on one process; ``broadcast_object_list`` from the decision rank, then a barrier,
   when the TRL host runs on several (``TRLHost._broadcast_decision``). The package
   is JSON-serializable by construction, which is the property that makes that
   substitution possible.
6. **Barrier.** Applied at one point, through the host's own accessors
   (apply-before-advance, Interactive Training 2
   ``yuntian-group/interactive-training``, tag ``v2.0.2``, ``session.py:352-397``).
7. **Record.** One :class:`~actuator.contract.records.DecisionRecord` per
   controller that decided, including the ones that decided *nothing* because
   anti-chatter suppressed them.

The shadow ladder (``off -> shadow -> guard -> active``) is per controller and
gates only step 4: in ``shadow`` the whole pipeline runs — clamp and slew included
— so the record shows exactly what would have been applied, stamped
``counterfactual: open_loop``.

Stdlib only.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from actuator.contract.events import (
    _COUNTER_KEY,
    AntiChatter,
    CadenceGate,
    EventBus,
    EventType,
    InputSpec,
    Subscription,
    SuppressionCause,
    TimeUnit,
    event_spec,
)
from actuator.contract.knobs import KnobRegistry, KnobSpec, OwnershipError, WriteProvenance
from actuator.contract.qualify import QualificationError, validate_declared_qualification
from actuator.contract.records import AuditLog, DecisionRecord, RecordInput
from actuator.contract.runscope import GUARDRAIL_RUN_SCOPED, RunStateJournal
from actuator.contract.signals import SignalFrame, SignalRegistry, SignalSpec, frame_digest
from actuator.contract.verbs import (
    VERB_SPECS,
    LatencyClass,
    Verb,
    VerbKind,
    latency_at_least,
    verb,
    verb_spec,
)
from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)

__all__ = [
    "GRAPH_CONTROLLER",
    "LADDER",
    "ActuatorSession",
    "ControlOutcome",
    "ControllerBinding",
    "DecisionPackage",
    "HostAdapter",
    "HostCapabilities",
    "HostDriver",
    "PreflightError",
    "PreflightFinding",
    "PreflightReport",
    "RollbackPolicy",
    "ShadowMode",
    "StepBudgetMismatch",
    "identity_broadcast",
    "make_binding",
    "preflight",
    "reconcile_steps",
]

CONTRACT_VERSION = 1

PATIENCE_COMPOSITION_WARN_STEPS = 25
"""Above this many steps of worst-case first-response delay, the loader says so.

``halt_patience``, the subscription's ``patience`` and ``cadence`` compose
*multiplicatively* and every individual declaration looks reasonable: a guardrail
written to catch a spike in 3 checks, attached at ``10step`` with a 3-tick
contract patience, responds in 50 steps."""

_LEVERAGE_GATED_KINDS = frozenset(
    {"pi", "cascade", "selector", "pack", "filtered_derivative"}
)
"""Feedback stages whose ACTIVE rung requires an adversarial objective.

Exciters and tuners are calibration machinery, feedforwards are declared open
loop schedules, and guardrails are safety interlocks. Gating any of those as a
feedback controller would disable calibration or weaken safety.

``filtered_derivative`` is gated because it writes the knob: the ``stooke_pid``
law's lowering puts the knob-less PI pack component in front of it and writes ``base +
derivative``, so with only the PI component gated, a pack that declares no plant-ID
requirement keeps the knob writer ACTIVE under undeclared leverage while its base
is capped, and the cap on the base never reaches the plant's input.
"""


class StepBudgetMismatch(ActuatorRefusal, ValueError):
    """A host's run length and the contract's StepBudget disagree.

    The StepBudget is a single frozen accounting of optimizer steps owned by the
    contract, and a floating step budget is a known trap. The recipe's
    ``total_optimizer_steps`` defines every phase boundary and therefore every
    phase-scoped ownership window; a host that runs a different number of steps
    produces a silently mis-phased run. For example, under the reference recipe's
    phases a 400-step budget driven for 40 steps would never leave ``warm``, so the
    PI would never own its knob and the guardrail's phase scoping would be wrong,
    with no note and no event.
    """


def reconcile_steps(
    budget: Any,
    *,
    steps: int | None,
    start_step: int = 0,
    until_step: int | None = None,
) -> int:
    """The contract's step count, or a refusal. There is only ever one derivation.

    ``steps=None`` derives the run length from the budget, which is the shape that
    cannot disagree. Passing a count is allowed so a host can *state* what it
    believes and be told when it is wrong.

    ``until_step`` is the one legitimate way to run *part* of a budget — stopping
    early to checkpoint, or resuming a leg of a longer run. It is a stop point
    **inside** the declared budget, so it cannot imply a second total and the phase
    schedule is the one the recipe declared. ``steps`` and ``until_step`` together
    are two derivations again, and are refused as such.
    """
    if budget is None:
        raise StepBudgetMismatch(
            "this session has no StepBudget, so nothing owns the run length. The "
            "contract owns it: declare 'budget: {total_optimizer_steps: N}' "
            "in the recipe."
        )
    total = int(budget.total_optimizer_steps)
    if start_step < 0:
        raise StepBudgetMismatch(f"start_step must be >= 0, got {start_step}")
    if start_step > total:
        raise StepBudgetMismatch(
            f"start_step {start_step} is past the declared budget of {total} "
            f"optimizer steps"
        )
    if until_step is not None:
        if steps is not None:
            raise StepBudgetMismatch(
                "run() was given both steps= and until_step=; that is two derivations "
                "of one number, which is the trap. Pass one."
            )
        until_step = int(until_step)
        if not start_step < until_step <= total:
            raise StepBudgetMismatch(
                f"until_step={until_step} is not inside the declared budget "
                f"({start_step} < until_step <= {total})"
            )
        return until_step - start_step
    if steps is None:
        return total - start_step
    steps = int(steps)
    if start_step + steps != total:
        raise StepBudgetMismatch(
            f"host asked to run {steps} step(s) from {start_step}, which ends at "
            f"{start_step + steps}, but the contract's StepBudget declares "
            f"{total} optimizer steps. Every phase boundary — and therefore every "
            f"phase-scoped ownership window — is computed from the budget, so a run "
            f"of a different length is silently mis-phased. Declare "
            f"total_optimizer_steps={start_step + steps} in the recipe, or call "
            f"run() without 'steps' and let the budget decide."
        )
    return steps

GRAPH_CONTROLLER = "__graph__"
"""The kernel's own safety responses (the non-finite HOLD escalation) are attributed
here. They are not shadowable: a graph that has been holding every stage for 25
ticks is not steering anything, and 'shadow mode' for that condition would mean
watching an outage in silence."""


@dataclass(frozen=True)
class RollbackPolicy:
    """Run-scoped bound on rollback, and why it cannot be controller state.

    A rollback restores controller state, because controller state is plant state.
    But the anti-chatter counter that would stop a *second* rollback is controller
    state too, so restoring it rewinds the very thing that was supposed to prevent
    the loop. Without this policy, a rollback whose target still contains the
    condition that caused it repeats without end, forking a new branch each time.

    So the rollback budget lives on the session, is **not** rewound by a rollback
    (same rule as the audit log), and escalates rather than looping:

    * inside ``cooldown_steps`` of the last rollback -> suppressed, recorded;
    * past ``max_rollbacks`` -> the verb becomes ``halt``, recorded with the cause.
    """

    cooldown_steps: int = 100
    max_rollbacks: int = 3


class ShadowMode:
    OFF = "off"
    SHADOW = "shadow"
    GUARD = "guard"
    ACTIVE = "active"


LADDER = (ShadowMode.OFF, ShadowMode.SHADOW, ShadowMode.GUARD, ShadowMode.ACTIVE)

MODE_AUTHORITIES = frozenset(
    {"config", "operator", "human", "preflight", "resume", "restore", "run_state"}
)
"""Who may move a controller on the ladder (humans/config only by default).

``preflight`` is the sensor-qualification cap, ``resume``/``restore``/``run_state``
are the run-scope machinery re-imposing a mode a checkpoint would have rewound.
Everything else has to be a person or a recipe. Whoever the actor, a move into
``active`` is held to the eligibility attachment there requires: a
journaled promotion the current declarations no longer qualify is refused, and the
resume or restore that carried it fails closed."""


def _rank(mode: str) -> int:
    try:
        return LADDER.index(mode)
    except ValueError:
        raise ValueError(f"unknown mode {mode!r}; the ladder is {list(LADDER)}") from None


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HostCapabilities:
    """What this host can actually do. Declared once, checked at preflight."""

    host_id: str
    events: frozenset[str] = frozenset()
    verbs: Mapping[str, str] = field(default_factory=dict)
    """verb kind -> latency class offered."""

    signals: tuple[SignalSpec, ...] = ()
    knobs: tuple[KnobSpec, ...] = ()
    checkpoint: str = "paired"
    """``bundled`` (controller state rides inside the host artifact), ``paired``
    (manifest-paired sidecar file) or ``none``."""

    run_dir: str | None = None
    """Where this host keeps its run artefacts. The contract puts the run-state
    journal here when the recipe declares no ``audit.path`` — a host that
    checkpoints must have somewhere for it, or preflight refuses (the whole
    RunScope guarantee is conditional on the journal existing)."""

    counters: frozenset[str] = frozenset()
    """Which of ``samples``/``tokens``/``wall_s`` this host puts on every frame. A
    ``cadence: "2048token"`` on a host that counts no tokens is not a cadence, it is
    a step count wearing a unit — preflight refuses rather than reinterpreting."""

    world_size: int = 1
    decision_rank: int = 0
    transport: str = "T1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "counters", frozenset(self.counters))
        object.__setattr__(self, "events", frozenset(self.events))
        for name in self.events:
            event_spec(name)
        for kind, latency in self.verbs.items():
            verb_spec(kind)
            if latency not in (
                LatencyClass.SYNC_THIS_STEP,
                LatencyClass.NEXT_STEP,
                LatencyClass.ASYNC,
            ):
                raise ValueError(f"verb {kind!r} declares unknown latency {latency!r}")
        missing = {EventType.RUN_START, EventType.STEP, EventType.RUN_END} - self.events
        if missing:
            raise ValueError(
                f"host {self.host_id!r} does not declare the required events "
                f"{sorted(missing)}. RUN_START/STEP/RUN_END are required of every "
                f"host: without them there is no control point and no clock."
            )
        if self.checkpoint not in ("bundled", "paired", "none"):
            raise ValueError(f"unknown checkpoint mode {self.checkpoint!r}")

    def verb_latency(self, kind: str) -> str | None:
        return self.verbs.get(kind)

    def as_dict(self) -> dict[str, Any]:
        return {
            "host_id": self.host_id,
            "transport": self.transport,
            "events": sorted(self.events),
            "verbs": dict(self.verbs),
            "signals": [s.name for s in self.signals],
            "knobs": [k.name for k in self.knobs],
            "checkpoint": self.checkpoint,
            "run_dir": self.run_dir,
            "counters": sorted(self.counters),
            "world_size": self.world_size,
            "decision_rank": self.decision_rank,
        }


@runtime_checkable
class HostAdapter(Protocol):
    """What a host must provide. The host owns the plant, always.

    Actuator never calls ``optimizer.step``, ``save`` or ``load``: it stages
    decisions and hands them back. That is the property that makes the simulated
    plant and a TRL trainer the same contract rather than two integrations.
    """

    def capabilities(self) -> HostCapabilities: ...

    def apply_verbs(self, outcome: ControlOutcome) -> None: ...

    def save_plant_checkpoint(self, tag: str, step: int) -> str: ...

    def restore_plant_checkpoint(self, ckpt_id: str) -> None: ...


@dataclass(frozen=True)
class DecisionPackage:
    """The unit that crosses ranks: *what was decided*, never *the deciding*.

    The rule is "decide once, broadcast, apply everywhere", and a broadcast hook
    alone does not deliver it: a barrier that applies the decision rank's own
    ``_staged`` list has nothing to apply on a follower, whose list is empty.

    This type is the shape that crosses. It is JSON-serializable by construction,
    it is what :meth:`ActuatorSession.apply_package` consumes, and the decision rank
    applies it through exactly the same call every other rank does. Substituting
    ``broadcast_object_list`` for :func:`identity_broadcast`, as the TRL host does on
    several processes, is then a change of the ``broadcast`` hook, not an API break.

    **Every field is consumed at the apply site.** A field that is serialized,
    tested for *presence* and never read is a promise the wire format makes and the
    code does not keep: ``effects`` applied only by the deciding rank would let a
    follower's controller configuration diverge from the leader's.

    ``replay`` is **deliberately absent**: carried and counted but never
    re-executed, it would be exactly such a promise.
    """

    step: int
    phase: str | None
    writes: tuple[WriteProvenance, ...] = ()
    """Applied through ``KnobRegistry.apply_barrier(writes=)`` on every rank."""

    verbs: tuple[Verb, ...] = ()
    """Handed to the host, or dropped and recorded ``expired`` past their TTL."""

    effects: tuple[Mapping[str, Any], ...] = ()
    """Cross-stage mutations, re-applied from their recorded post-state on every
    rank via ``ControllerGraph.apply_effect_record`` — idempotent, so the deciding
    rank runs the same path."""

    decided_at_step: int = 0
    """Checked against the applying step: a package from the future is refused, and
    the measured lag is published on ``STEP``."""

    frame_digest: str = ""
    """Published on ``STEP`` on every rank: which observation the decision was made from."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "v": CONTRACT_VERSION,
            "step": self.step,
            "phase": self.phase,
            "writes": [w.as_dict() for w in self.writes],
            "verbs": [v.as_dict() for v in self.verbs],
            "effects": [dict(e) for e in self.effects],
            "decided_at_step": self.decided_at_step,
            "frame_digest": self.frame_digest,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DecisionPackage:
        return cls(
            step=int(d["step"]),
            phase=d.get("phase"),
            writes=tuple(WriteProvenance.from_dict(w) for w in d.get("writes", ())),
            verbs=tuple(Verb.from_dict(v) for v in d.get("verbs", ())),
            effects=tuple(dict(e) for e in d.get("effects", ())),
            decided_at_step=int(d.get("decided_at_step", d["step"])),
            frame_digest=str(d.get("frame_digest", "")),
        )

    def digest(self) -> str:
        return _package_digest(self.as_dict())


@runtime_checkable
class HostDriver(Protocol):
    """What a host must expose to be *driven* — the conformance battery's surface.

    ``HostAdapter`` says what a host can do; this says how a test moves it. The
    split matters because a battery that calls ``host.run(session, steps=N)`` (not
    on any Protocol — a TRL adapter is driven by ``Trainer.train()``), reads
    ``host._knob_values`` (a private dict), calls ``host._apply`` with a hand-rolled
    stub object, or passes simulator-specific fault kwargs to its factory is welded
    to the simulator, and "any adapter must pass this file" is then true of no test
    body. Every method here is public, host-neutral, and enough to write the
    battery against.
    """

    def capabilities(self) -> HostCapabilities: ...

    def advance(self, session: Any, *, steps: int | None = None, start_step: int = 0) -> Any:
        """Drive the loop. ``steps`` is reconciled against the contract's budget."""

    def step_once(self, session: Any, step: int, phase: str | None) -> ControlOutcome:
        """One control point, for tests that need to look between ticks."""

    def knob_value(self, name: str) -> float:
        """Readback of an applied knob, without reaching into host internals."""

    def counters_per_step(self) -> Mapping[str, float]:
        """How much of each declared counter one optimizer step is worth."""


def identity_broadcast(package: Mapping[str, Any], *, decision_rank: int = 0) -> dict:
    """The one-process broadcast: there is one rank, so the decision is already everywhere.

    The signature is the shape the multi-process one has (``broadcast_object_list``
    from ``decision_rank`` then a barrier, ``TRLHost._broadcast_decision``), and the
    package is JSON-round-tripped here so a package that would not survive that
    broadcast fails on one process instead of only across several.
    """
    return json.loads(json.dumps(package, default=str))


# ---------------------------------------------------------------------------
# Controller bindings
# ---------------------------------------------------------------------------


@dataclass
class ControllerBinding:
    """One attached controller: a kernel stage plus its contract-level declarations."""

    controller_id: str
    stage: Any
    subscription: Subscription
    mode: str = ShadowMode.SHADOW
    writes: tuple[str, ...] = ()
    verbs: tuple[str, ...] = ()
    required_events: tuple[str, ...] = ()
    required_latency: Mapping[str, str] = field(default_factory=dict)
    required_on_load: bool = False
    """Composer's ``Algorithm.required_on_load`` (``algorithm.py:62-65``): this
    controller permanently mutated the plant, so resuming a checkpoint that used it
    without re-attaching it must fail preflight."""

    carry_state_on_promotion: bool = False
    verb_ttl_steps: int | None = None
    """How long a decision stays applicable, in steps. ``None`` means "at the next
    legal boundary, whenever that is" — correct where the barrier is the tick that
    decided, as it is for every host here. With a TTL set, a verb that reaches the
    barrier past it is recorded with an ``expired`` outcome rather than applied."""

    phases: tuple[str, ...] | None = None
    gate: CadenceGate = field(init=False)
    anti: AntiChatter = field(init=False)

    def __post_init__(self) -> None:
        _rank(self.mode)
        stage_id = getattr(self.stage, "stage_id", None)
        if stage_id is not None and stage_id != self.controller_id:
            # Caught at bind time rather than as a WiringError out of
            # ``graph.step(dormant=...)`` on the first decimated tick, which is a
            # confusing place to learn that two names disagree.
            raise ValueError(
                f"binding controller_id {self.controller_id!r} does not match its "
                f"stage's id {stage_id!r}; the contract addresses a controller by one "
                f"name and the graph by the other"
            )
        self.gate = CadenceGate(self.subscription)
        self.anti = AntiChatter(self.subscription)
        if self.phases is None:
            self.phases = getattr(self.stage, "phases", None)

    @property
    def version(self) -> str:
        return str(getattr(self.stage, "version", "1.0"))

    @property
    def kind(self) -> str:
        return str(getattr(self.stage, "kind", "stage"))

    def writes_live(self) -> bool:
        return self.mode == ShadowMode.ACTIVE

    def verbs_live(self) -> bool:
        return self.mode in (ShadowMode.GUARD, ShadowMode.ACTIVE)

    @property
    def write_deadband(self) -> float | None:
        """The deadband this controller's writes are staged with: none for a
        controller law (``Stage.debounced_writes`` says why); otherwise the
        subscription's, or the knob's own when the subscription sets none."""
        if not getattr(self.stage, "debounced_writes", True):
            return 0.0
        return self.subscription.deadband

    def state_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "gate": self.gate.state_dict(),
            "anti": self.anti.state_dict(),
        }

    def load_state_dict(self, d: Mapping[str, Any], *, with_mode: bool = True) -> None:
        """Restore this binding. ``with_mode=False`` leaves the rung alone.

        The rung is **run-scoped** (see :mod:`actuator.contract.runscope`): a
        rollback that silently demoted an operator's promotion back to ``shadow``
        would leave the plant unregulated while every subsequent record claimed that
        had always been the configuration, and the contract reserves mode changes to
        humans/config *and requires them to be audited*.
        """
        if with_mode:
            self.mode = d.get("mode", self.mode)
        self.gate.load_state_dict(d.get("gate", {}))
        self.anti.load_state_dict(d.get("anti", {}))


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


class PreflightError(ActuatorRefusal, RuntimeError):
    """The declared assembly cannot run on the declared host.

    The most operator-actionable event this tool produces. It is a ``RuntimeError``,
    so a CLI that inferred "refusal" from a tuple of builtin bases would exit **1
    with a traceback** on ``actuator run``; membership in :class:`ActuatorRefusal`
    is declared instead.
    """

    def __init__(self, report: PreflightReport) -> None:
        self.report = report
        super().__init__(report.summary())


@dataclass(frozen=True)
class PreflightFinding:
    severity: str
    """``refuse`` | ``degrade`` | ``note``."""

    code: str
    controller: str
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "controller": self.controller,
            "detail": self.detail,
        }


@dataclass
class PreflightReport:
    findings: list[PreflightFinding] = field(default_factory=list)
    capped: dict[str, str] = field(default_factory=dict)
    qualifications: dict[str, Any] = field(default_factory=dict)
    """``signal -> Qualification``, **recomputed here** from the evidence the recipe
    carries, for every signal that authorized an active binding. The receipt prints
    the verdict this produced, never the boolean the recipe declared."""

    host: dict[str, Any] = field(default_factory=dict)
    complete: bool = True
    """False when the report could not be produced against a host.

    Every capability refusal, every authority check against declared writers and
    the sensor-qualification cap are host-conditional. A host-less lint that
    returned a clean empty report would say PASS about a recipe preflight refuses,
    which is the worst possible answer for the one caller — CI — that cannot tell.
    """

    @property
    def refusals(self) -> list[PreflightFinding]:
        return [f for f in self.findings if f.severity == "refuse"]

    @property
    def ok(self) -> bool:
        """No refusals. Ask :attr:`complete` before believing it."""
        return not self.refusals

    @property
    def verdict(self) -> str:
        if not self.complete:
            return "incomplete"
        return "pass" if self.ok else "refused"

    def add(self, severity: str, code: str, controller: str, detail: str) -> None:
        self.findings.append(PreflightFinding(severity, code, controller, detail))

    def raise_if_refused(self) -> PreflightReport:
        if self.refusals:
            raise PreflightError(self)
        return self

    def summary(self) -> str:
        if not self.complete:
            notes = [f"  [{f.code}] {f.controller}: {f.detail}" for f in self.findings]
            return "\n".join(["preflight INCOMPLETE (no host bound):", *notes])
        if self.ok:
            return f"preflight passed with {len(self.findings)} note(s)"
        lines = ["preflight REFUSED this assembly:"]
        lines += [f"  [{f.code}] {f.controller}: {f.detail}" for f in self.refusals]
        degraded = [f for f in self.findings if f.severity == "degrade"]
        lines += [f"  (degraded) [{f.code}] {f.controller}: {f.detail}" for f in degraded]
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "complete": self.complete,
            "verdict": self.verdict,
            "host": dict(self.host),
            "capped": dict(self.capped),
            "qualifications": {k: v.as_dict() for k, v in self.qualifications.items()},
            "findings": [f.as_dict() for f in self.findings],
        }


def preflight(
    caps: HostCapabilities,
    bindings: Sequence[ControllerBinding],
    *,
    knobs: KnobRegistry,
    signals: SignalRegistry,
    phases: Sequence[str] | None = None,
    run_journal: Any = None,
    max_consecutive_holds: int | None = None,
    objective_leverage: str | None = None,
) -> PreflightReport:
    """Match declared capabilities against declared requirements, once, up front.

    Composer detects intervention conflicts at run time with a warning pass; the
    AHC moves the whole class to registration time, because a preflight report is
    a thing an operator reads before a run and a runtime warning is a thing they
    find in a log after an incident.
    """
    report = PreflightReport(host=caps.as_dict())

    # -- the run-scope journal must exist ----------------------------------
    if caps.checkpoint != "none" and run_journal is None:
        report.add(
            "refuse",
            "runscope.no_journal",
            "-",
            "this host checkpoints but the run has nowhere to keep its run-state "
            "journal: declare audit.path in the recipe, or have the host declare a "
            "run_dir. Without the journal every run-scoped guarantee silently "
            "reverts on a resume — an operator's promotion back to 'shadow', "
            "oscillations back to 0, had_prior_rollback back to False — with no "
            "MODE_CHANGE and no warning (actuator.contract.runscope).",
        )

    for b in bindings:
        # -- events -------------------------------------------------------
        for name in (*b.required_events, *b.subscription.requires, b.subscription.event):
            if name not in caps.events:
                report.add(
                    "refuse",
                    "capability.event",
                    b.controller_id,
                    f"requires event {name!r}, which host {caps.host_id!r} does not emit "
                    f"(it emits {sorted(caps.events)})",
                )

        # -- verbs + latency ----------------------------------------------
        for kind in b.verbs:
            offered = caps.verb_latency(kind)
            if offered is None:
                report.add(
                    "refuse",
                    "capability.verb",
                    b.controller_id,
                    f"may emit verb {kind!r}, which host {caps.host_id!r} does not "
                    f"support (it supports {sorted(caps.verbs)})",
                )
                continue
            required = b.required_latency.get(kind)
            if required is not None and not latency_at_least(offered, required):
                report.add(
                    "refuse",
                    "capability.latency",
                    b.controller_id,
                    f"requires {kind}@{required} but host offers {kind}@{offered}. "
                    f"Degrade the requirement explicitly if that is acceptable — a "
                    f"same-step interlock that silently became a next-step one is the "
                    f"failure this check exists to prevent.",
                )

        # -- cadence / cooldown units the host cannot count ------------------
        for label, cadence in (
            ("cadence", b.subscription.cadence),
            ("cooldown", b.subscription.cooldown),
            *(
                (f"max_staleness on {i.name!r}", i.max_staleness)
                for i in b.subscription.inputs
            ),
        ):
            if cadence is None or cadence.unit == TimeUnit.STEP:
                continue
            key = _COUNTER_KEY[cadence.unit]
            if key not in caps.counters:
                report.add(
                    "refuse",
                    "capability.counter",
                    b.controller_id,
                    f"declares {label} {cadence} but host {caps.host_id!r} does not "
                    f"put {key!r} on its frames (it counts {sorted(caps.counters)}). "
                    f"Comparing a {cadence.unit} budget against the step index is a "
                    f"unit error the Cadence type exists to make impossible — on a "
                    f"4,096-token/step host a '2048token' cooldown behaves as 2048 "
                    f"steps, a 4,096x over-suppression recorded as an honest-looking "
                    f"'suppressed_by: cooldown'.",
                )

        # -- ACTIVE eligibility: leverage, checkability, the sensor gate ----
        # One evaluation shared with set_mode's promotion path.
        _rung_eligibility(
            b,
            b.mode,
            signals=signals,
            objective_leverage=objective_leverage,
            report=report,
        )

        # -- writes --------------------------------------------------------
        for knob in b.writes:
            if knob not in knobs.names:
                report.add(
                    "refuse",
                    "capability.knob",
                    b.controller_id,
                    f"writes {knob!r}, which is not a declared knob "
                    f"({list(knobs.names)})",
                )
                continue
            spec = knobs.spec(knob)
            if not spec.writer_ids:
                report.add(
                    "refuse",
                    "authority.unowned",
                    b.controller_id,
                    f"writes {knob!r}, which declares no writers at all",
                )
            elif b.controller_id not in spec.writer_ids:
                report.add(
                    "refuse",
                    "authority.undeclared",
                    b.controller_id,
                    f"writes {knob!r} but is not among its declared writers "
                    f"{list(spec.writer_ids)}",
                )

        # -- composed response delay ---------------------------------------
        worst = _worst_case_response(b)
        cadence_n = b.subscription.cadence.n
        escalation = None if max_consecutive_holds is None else max_consecutive_holds * cadence_n
        parts = []
        if worst is not None and worst > PATIENCE_COMPOSITION_WARN_STEPS:
            parts.append(
                f"worst-case first response ~{worst} steps (patience "
                f"{b.subscription.patience} x cadence {b.subscription.cadence}, "
                f"composed with the controller's own debounce)"
            )
        if escalation is not None and escalation > PATIENCE_COMPOSITION_WARN_STEPS:
            # The kernel's own safety response is subject to the same product: a
            # decimated controller on a dead sensor escalates after
            # max_consecutive_holds *offered* ticks, i.e. that many x cadence steps:
            # with 25 holds, a sensor dead from step 140 halts the run near step 165
            # at cadence 1 and near step 390 at cadence 10.
            parts.append(
                f"non-finite escalation ~{escalation} steps "
                f"({max_consecutive_holds} holds x cadence {b.subscription.cadence}) "
                f"— the kernel's own safety response is multiplied by cadence too"
            )
        if parts:
            report.add(
                "note",
                "patience.composition",
                b.controller_id,
                "; ".join(parts)
                + ". These debounces multiply and every individual declaration "
                "looks reasonable.",
            )

        # -- the guard rung is not a conservative under-approximation ---------
        targets = getattr(b.stage, "derate_targets", ())
        if targets and _rank(b.mode) < _rank(ShadowMode.ACTIVE):
            report.add(
                "note",
                "ladder.derate_asymmetry",
                b.controller_id,
                f"declares derate_targets {list(targets)} at mode {b.mode!r}. A "
                f"derate is a write into another controller's configuration, so it "
                f"is withheld below 'active' — while this guardrail's *terminal* "
                f"responses (halt, rollback) stay live at 'guard'. So at 'guard' it "
                f"will halt where at 'active' it would have derated and continued: "
                f"'guard' is not a conservative under-approximation of 'active' for "
                f"a graduated tripwire.",
            )

    # -- knob ownership windows -------------------------------------------
    try:
        knobs.validate_ownership(phases)
    except OwnershipError as exc:
        report.add("refuse", "authority.window", "-", str(exc))

    # -- host knobs the kernel never declared ------------------------------
    for spec in caps.knobs:
        if spec.name not in knobs.names:
            report.add(
                "note",
                "knob.unused",
                "-",
                f"host offers knob {spec.name!r} that no controller declares",
            )
    return report


def _rung_eligibility(
    b: ControllerBinding,
    mode: str,
    *,
    signals: SignalRegistry,
    objective_leverage: str | None,
    report: PreflightReport,
) -> None:
    """What attaching ``b`` at ``mode`` requires of its leverage and its inputs.

    ONE evaluation with two callers: :func:`preflight` applies it at
    the rung each binding is declared at, and :meth:`ActuatorSession.set_mode`
    applies it to a promotion into ``active``. With the leverage gate and the
    sensor gate run only for bindings *declared* active at preflight, a controller
    declared ``shadow`` and promoted mid-run would reach ACTIVE through neither
    gate. One function for both doors is what keeps them from drifting apart.

    Findings, caps and recomputed qualifications land on ``report`` exactly as
    preflight records them. What a cap *means* is the caller's:
    at attach the controller runs at ``guard``; at a promotion the request is
    refused, because silently landing an operator on a different rung than
    the one asked for is the unaudited governance action the contract forbids.
    """
    if mode == ShadowMode.ACTIVE:
        # A Pack carrying transferred feedback gains (loader.py
        # `_pack_active_refusal`). The loader refuses it declared active at
        # build; this is the same rule for every other route to the rung.
        active_refusal = getattr(b.stage, "active_refusal", None)
        if active_refusal:
            report.add("refuse", "pack.active_refusal", b.controller_id, str(active_refusal))
    if mode == ShadowMode.ACTIVE and b.kind in _LEVERAGE_GATED_KINDS:
        if objective_leverage == "aligned":
            report.add(
                "refuse",
                "leverage.aligned",
                b.controller_id,
                f"feedback stage {b.controller_id!r} is active under a declared "
                "aligned objective/property pairing, so it is refused: where the "
                "training pressure and the preserved property share a gradient "
                "direction, the controller has nothing to trade and feedback has "
                "no leverage. Use shadow to measure or guard for safety "
                "responses; only a declared adversarial pairing may authorize "
                "active feedback, still subject to the sensor and plant-ID "
                "gates.",
            )
        elif objective_leverage is None:
            # UNDECLARED leverage is the weakest evidentiary state, so it
            # cannot hold the strongest permission. Same fail-closed
            # direction as the sensor gate below: capped at guard, loudly,
            # not refused — measurement and safety responses stay available.
            report.capped[b.controller_id] = ShadowMode.GUARD
            report.add(
                "degrade",
                "leverage.undeclared",
                b.controller_id,
                f"feedback stage {b.controller_id!r} is active but "
                "run.objective_leverage is undeclared, so nothing states "
                "whether the training pressure genuinely opposes the "
                "preserved property. Sensors fail closed until qualified "
                "and leverage fails the same way: capping this "
                "controller at 'guard'. Declare run.objective_leverage: "
                "'adversarial' when the run's declared (pressure, property) "
                "pair is in genuine tension, or 'aligned' to record why "
                "active feedback is refused.",
            )

    # -- qualification must be *checkable* --------------------------------
    if _rank(mode) >= _rank(ShadowMode.GUARD):
        enumerable = getattr(b.stage, "sensor_names", None)
        if not b.subscription.inputs and not callable(enumerable):
            report.add(
                "refuse",
                "sensor.unenumerable",
                b.controller_id,
                f"is attached at mode {mode!r} but declares no inputs and its "
                f"stage cannot enumerate them (no sensor_names()). Sensor "
                f"qualification is checked per declared input, so a "
                f"controller whose inputs cannot be enumerated is one the cap "
                f"can never fire for. Pass inputs= on the binding.",
            )
        elif not b.subscription.inputs and callable(enumerable) and enumerable():
            report.add(
                "refuse",
                "sensor.undeclared",
                b.controller_id,
                f"is attached at mode {mode!r} with an empty input declaration "
                f"while its stage reads {list(enumerable())}. Two declarations of "
                f"one fact that disagree; the qualification check would see "
                f"nothing to check.",
            )

    # -- signals -------------------------------------------------------
    for spec in b.subscription.inputs:
        if spec.name not in signals.names:
            report.add(
                "refuse",
                "capability.signal",
                b.controller_id,
                f"reads {spec.name!r}, which is not in the declared read surface "
                f"{list(signals.names)}",
            )
            continue
        if mode != ShadowMode.ACTIVE:
            continue
        signal_spec = signals.spec(spec.name)
        if signal_spec.qualified and not signal_spec.qualification:
            # A bare ``qualified: true`` is not evidence, so it is not honoured.
            # Treated as **unqualified** rather than refused: declaring nothing
            # is an omission, and what happens to an unqualified sensor is already
            # prescribed (the cap below). What matters is that deleting your evidence
            # cannot be an easier route to steering than fabricating it — that
            # would be a gate with a hole exactly the shape of the gate.
            report.capped[b.controller_id] = ShadowMode.GUARD
            report.add(
                "degrade",
                "sensor.unbacked",
                b.controller_id,
                f"input {spec.name!r} declares qualified: true with no "
                f"qualification evidence at all. The boolean is a claim, not a "
                f"gate result, so it is not honoured and this controller is "
                f"capped at 'guard'. Declare qualification.samples — sensor "
                f"and target measured on THIS plant at the same checkpoints, "
                f"with samples.plant.model naming it, or the path of a "
                f"qualification-samples artifact from a sampling run on this "
                f"model — or that artifact pinned by content "
                f"({{path, sha256}}), which the gate verifies against the "
                f"bytes on disk — to have the correlation gate re-run here "
                f"on the samples' innovations.",
            )
            continue
        if not signal_spec.qualified:
            # An unqualified sensor may inform a guardrail; it may not
            # authorize steering. The controller is capped, loudly, not refused.
            report.capped[b.controller_id] = ShadowMode.GUARD
            report.add(
                "degrade",
                "sensor.unqualified",
                b.controller_id,
                f"input {spec.name!r} has not passed the correlation gate"
                f"; capping this controller at 'guard'. Qualify the "
                f"sensor or declare the controller at guard in the recipe.",
            )
            continue
        # ``qualified: true`` is a *claim*. This is the only place it has a
        # consequence — it is what lets an active binding through the cap above —
        # so it is the only place worth checking it, and it is checked here for
        # every host rather than at each adapter's own attach seam. The gate is
        # re-run from the samples the recipe carries; a claim with nothing
        # behind it, one that fails the thresholds, or one whose declared
        # summary disagrees with its own data is a **refusal**, not a cap.
        try:
            verdict = validate_declared_qualification(spec.name, signal_spec.as_dict())
        except QualificationError as exc:
            report.add("refuse", "sensor.unbacked", b.controller_id, str(exc))
            continue
        if verdict is not None:
            # The WHOLE verdict, deliberately — including
            # ``samples_path``/``samples_sha256``, the identity of the bytes
            # the gate just ran on. ``PreflightReport.as_dict``
            # serializes this map and the adapters' receipts print it as
            # ``qualified_signals``, so recording the object here is what
            # makes the consuming run's own record say WHICH evidence lifted
            # its guard cap. Copying selected fields out would put the
            # identity one refactor away from being dropped silently.
            report.qualifications[spec.name] = verdict


# ---------------------------------------------------------------------------
# The outcome of one control point
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Offer:
    """A withheld tick that did not come from the cadence gate."""

    suppressed_by: str
    detail: str = ""
    due: bool = False


@dataclass
class _StagedDecision:
    """The decision rank's private context for one control point.

    Everything a follower does *not* have: the audit rows, the shadow arms, the
    graph's own events. :meth:`ActuatorSession.apply_package` works with or without
    it, which is what makes the follower path real rather than notional.
    """

    records: list[DecisionRecord] = field(default_factory=list)
    live_verbs: list[Verb] = field(default_factory=list)
    shadow_writes: list[WriteProvenance] = field(default_factory=list)
    shadow_verbs: list[Verb] = field(default_factory=list)
    shadow_effects: list[Mapping[str, Any]] = field(default_factory=list)
    graph_events: tuple[Mapping[str, Any], ...] = ()
    dormant: tuple[str, ...] = ()
    held: tuple[str, ...] = ()
    suppressed: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class ControlOutcome:
    """What the host must do, and what the kernel already did.

    Interactive Training 2's ``StepControl`` (``core/control.py:10-20``) with the
    audit attached:
    the host reads the flags, the kernel keeps the receipts.
    """

    step: int
    phase: str | None
    applied_writes: tuple[WriteProvenance, ...] = ()
    shadow_writes: tuple[WriteProvenance, ...] = ()
    verbs: tuple[Verb, ...] = ()
    shadow_verbs: tuple[Verb, ...] = ()
    expired_verbs: tuple[Verb, ...] = ()
    records: tuple[DecisionRecord, ...] = ()
    dormant: tuple[str, ...] = ()
    held: tuple[str, ...] = ()
    suppressed: tuple[tuple[str, str], ...] = ()
    graph_events: tuple[Mapping[str, Any], ...] = ()
    effects: tuple[Mapping[str, Any], ...] = ()
    reapplied_effects: tuple[Mapping[str, Any], ...] = ()
    """Effects this rank had to (re-)apply from the package. Empty on the deciding
    rank, where they already landed mid-tick."""

    lag_steps: int = 0
    seq_by_verb: dict[Verb, int] = field(default_factory=dict)

    def _has(self, kind: str) -> bool:
        return any(v.kind == kind for v in self.verbs)

    def _first(self, kind: str) -> Verb | None:
        return next((v for v in self.verbs if v.kind == kind), None)

    @property
    def halt(self) -> bool:
        return self._has(VerbKind.HALT)

    @property
    def skip_step(self) -> bool:
        return self._has(VerbKind.SKIP_STEP)

    @property
    def skip_batch(self) -> bool:
        return self._has(VerbKind.SKIP_BATCH)

    @property
    def pause(self) -> bool:
        return self._has(VerbKind.PAUSE_SUBPROCESS)

    @property
    def rollback(self) -> Verb | None:
        return self._first(VerbKind.ROLLBACK)

    @property
    def save_checkpoint(self) -> Verb | None:
        return self._first(VerbKind.SAVE_CHECKPOINT)

    @property
    def eval_requests(self) -> tuple[Verb, ...]:
        return tuple(v for v in self.verbs if v.kind == VerbKind.REQUEST_EVAL)

    def knob_writes(self) -> dict[str, float]:
        return {w.knob: w.applied for w in self.applied_writes}


# ---------------------------------------------------------------------------
# The session
# ---------------------------------------------------------------------------


class ActuatorSession:
    """The kernel facade a host talks to.

    The analogue of Interactive Training 2's ``TrainingSession``.
    """

    def __init__(
        self,
        *,
        run_id: str,
        graph: Any,
        knobs: KnobRegistry,
        signals: SignalRegistry,
        bindings: Sequence[ControllerBinding],
        audit: AuditLog | None = None,
        bus: EventBus | None = None,
        phases: Any = None,
        budget: Any = None,
        broadcast: Callable[..., dict] = identity_broadcast,
        decision_rank: int = 0,
        rank: int = 0,
        rollback_policy: RollbackPolicy | None = None,
        run_journal: RunStateJournal | None = None,
        provenance_config: Mapping[str, Any] | None = None,
        objective_leverage: str | None = None,
    ) -> None:
        self.run_id = run_id
        self.graph = graph
        self.knobs = knobs
        self.signals = signals
        self.bindings: list[ControllerBinding] = list(bindings)
        self._by_id = {b.controller_id: b for b in self.bindings}
        if len(self._by_id) != len(self.bindings):
            raise ValueError("duplicate controller id among bindings")
        self.audit = audit or AuditLog(run_id=run_id)
        self.bus = bus or EventBus(run_id=run_id)
        self.phases = phases
        self.budget = budget
        self.broadcast = broadcast
        self.decision_rank = decision_rank
        self.rank = rank
        self.capabilities: HostCapabilities | None = None
        self.report: PreflightReport | None = None
        self.controller_state: str | None = None
        self.rollback_policy = rollback_policy or RollbackPolicy()
        self.rollback_history: list[int] = []
        """Run-scoped, never rewound by a rollback. See :class:`RollbackPolicy`."""

        self.run_journal = run_journal
        self._provenance_config = (
            None if provenance_config is None else dict(provenance_config)
        )
        self._provenance: dict[str, Any] | None = None
        self.objective_leverage = objective_leverage
        self._last_phase: str | None = None
        # One stable-value key may map to multiple ordinals: a decision can carry
        # value-equal verbs, while the broadcast round trip reconstructs equivalent
        # Verb objects before host confirmation. The FIFO preserves emitted order.
        self._verb_refs: dict[Verb, list[tuple[int, int]]] = {}
        self._latched: dict[str, bool] = {}
        self._active_eligible: set[str] = set()
        """Bindings already found eligible for ``active`` — by preflight at their
        declared rung, or by an admitted promotion. A promotion of one of these
        is not re-litigated; every other promotion into ``active`` is
        held to :func:`_rung_eligibility` first."""
        self._started = False

    # -- attachment -------------------------------------------------------

    def binding(self, controller_id: str) -> ControllerBinding:
        try:
            return self._by_id[controller_id]
        except KeyError:
            raise KeyError(
                f"no controller {controller_id!r} attached; have {sorted(self._by_id)}"
            ) from None

    def bind_host(self, caps: HostCapabilities, *, strict: bool = True) -> PreflightReport:
        """Preflight the assembly against a host and record the verdict."""
        phase_names = tuple(self.phases.names) if self.phases is not None else None
        report = preflight(
            caps,
            self.bindings,
            knobs=self.knobs,
            signals=self.signals,
            phases=phase_names,
            run_journal=self.run_journal,
            max_consecutive_holds=getattr(self.graph, "max_consecutive_holds", None),
            objective_leverage=self.objective_leverage,
        )
        self.capabilities = caps
        if caps.decision_rank != self.decision_rank:
            # The host's declaration wins, and the change is logged: a session that
            # kept its own default would disagree with the host about where
            # deciding happens.
            logger.info(
                "adopting host %s's declared decision_rank %d (session had %d)",
                caps.host_id, caps.decision_rank, self.decision_rank,
            )
            self.decision_rank = caps.decision_rank
        self.report = report
        refused = {f.controller for f in report.refusals}
        self._active_eligible = {
            b.controller_id
            for b in self.bindings
            if b.mode == ShadowMode.ACTIVE
            and b.controller_id not in report.capped
            and b.controller_id not in refused
        }
        self.bus.publish(EventType.PREFLIGHT, step=0, payload=report.as_dict())
        self.audit.note("preflight", report.as_dict(), step=0)
        for controller_id, cap in report.capped.items():
            binding = self._by_id[controller_id]
            if _rank(binding.mode) > _rank(cap):
                self.set_mode(
                    controller_id,
                    cap,
                    reason="preflight cap",
                    actor="preflight",
                    step=0,
                )
        if strict:
            report.raise_if_refused()
        return report

    def run_start(self, *, step: int = 0, manifest: Mapping[str, Any] | None = None) -> None:
        if self._provenance is None and self._provenance_config is not None:
            # Imported at the run boundary, not at contract import: provenance is
            # stdlib-only, but building a dormant assembly should not spawn git
            # subprocesses or enumerate the environment. The facts are captured
            # immediately before the first run row exists.
            from actuator.audit.provenance import capture_run_provenance

            self._provenance = capture_run_provenance(
                self._provenance_config
            ).as_dict()
        payload = {
            "run_id": self.run_id,
            "contract_v": CONTRACT_VERSION,
            "objective_leverage": self.objective_leverage,
            "controllers": [
                {
                    "id": b.controller_id,
                    "version": b.version,
                    "kind": b.kind,
                    "mode": b.mode,
                    "writes": list(b.writes),
                    "verbs": list(b.verbs),
                    "phases": list(b.phases) if b.phases else None,
                    "cadence": str(b.subscription.cadence),
                }
                for b in self.bindings
            ],
            "knobs": self.knobs.catalog(),
            "signals": self.signals.catalog(),
            "host": self.capabilities.as_dict() if self.capabilities else None,
            **dict(manifest or {}),
            # Derived last: a host manifest may add facts, but it may not replace
            # the config/code/environment identity captured by the contract.
            "provenance": self._provenance,
        }
        self.bus.publish(EventType.RUN_START, step=step, payload=payload)
        self.audit.note("run.start", payload, step=step)
        self._started = True

    def run_end(self, *, step: int, status: str = "completed") -> None:
        self.journal_run_state(durable=True)
        payload = {"status": status, "seq": self.audit.seq}
        self.bus.publish(EventType.RUN_END, step=step, payload=payload)
        self.audit.note("run.end", payload, step=step)

    # -- shadow ladder ----------------------------------------------------

    def set_mode(
        self,
        controller_id: str,
        mode: str,
        *,
        reason: str,
        actor: str = "config",
        step: int = 0,
        carry_state: bool | None = None,
    ) -> dict[str, Any]:
        """Move one controller on the ladder. Always audited.

        Promotion into ``active`` resets what the stage kind declares
        (``Stage.reset_on_promotion``: a PI's previous error and EMA, a pack law's
        previous error; a guardrail's latch is kept, since a shadowed guardrail never
        enters a halted state), so its first active tick
        engages without a proportional step. Under the velocity-form PI the
        integrator is the knob itself, read back from the plant, so a shadowed PI
        carries no wound-up integral into the promotion. ``carry_state=True`` keeps
        the memory, and the record says so (``integral_reset``, a stored key).

        **Promotion into ``active`` is held to the eligibility attachment at
        ``active`` requires**: the same leverage gate, sensor gate and
        Pack refusal, by the same function preflight runs
        (:func:`_rung_eligibility`). A binding preflight already found eligible
        is not re-litigated. One that, attached at ``active``, would have been
        capped or refused is refused here with that gate's own finding, the
        refusal is noted in the audit as ``mode.refused``, and the binding stays
        where it was. Promotions to the lower rungs are not held to these gates:
        below ``active`` no write reaches the plant, and authorizing such a write is
        what the gates exist for.
        """
        binding = self.binding(controller_id)
        old = binding.mode
        _rank(mode)
        if actor not in MODE_AUTHORITIES:
            # The contract reserves mode changes to humans/config. A free-form
            # string is not an authority model: the actor has to be one the contract
            # recognises, so the audit row names a real party.
            raise PermissionError(
                f"actor {actor!r} may not change a controller's mode. Mode changes "
                f"are governance actions reserved to {sorted(MODE_AUTHORITIES)}"
                f"; a controller cannot promote itself."
            )
        promoting = _rank(mode) > _rank(old)
        if (
            promoting
            and mode == ShadowMode.ACTIVE
            and controller_id not in self._active_eligible
        ):
            self._admit_promotion(binding, old, reason=reason, actor=actor, step=step)
        carry = binding.carry_state_on_promotion if carry_state is None else carry_state
        reset = False
        if promoting and mode == ShadowMode.ACTIVE and not carry:
            resetter = getattr(binding.stage, "reset_on_promotion", None)
            reset = bool(resetter()) if callable(resetter) else False
        binding.mode = mode
        payload = {
            "controller": controller_id,
            "from": old,
            "to": mode,
            "reason": reason,
            "actor": actor,
            "integral_reset": reset,
            "carry_state": carry,
        }
        self.bus.publish(EventType.MODE_CHANGE, step=step, payload=payload)
        self.audit.note("mode.change", payload, step=step)
        # A governance action is exactly the kind of run-scoped change that must not
        # be lost to a power cut between barriers.
        self.journal_run_state(durable=True)
        return payload

    def _admit_promotion(
        self, binding: ControllerBinding, old: str, *, reason: str, actor: str, step: int
    ) -> None:
        """Refuse a promotion into ``active`` that attachment there would not grant.

        The refusal is noted before it is raised (``decision.refused``):
        a governance request that was turned down is part of the record, and
        ``mode.change`` stays the row of changes that happened. An admitted
        promotion's recomputed qualifications join the preflight report's, so
        the receipt names the evidence that authorized the steering whichever
        door it came through.
        """
        check = PreflightReport()
        _rung_eligibility(
            binding,
            ShadowMode.ACTIVE,
            signals=self.signals,
            objective_leverage=self.objective_leverage,
            report=check,
        )
        cid = binding.controller_id
        if check.refusals or cid in check.capped:
            at_attach = "refused" if check.refusals else "capped at 'guard'"
            outcome = f"refused; stays at {old!r}"
            # The findings are preflight's own texts, worded for an attachment
            # ("capping this controller at 'guard'"); these two keys say what
            # happened here, where nothing was capped and the request was refused.
            self.audit.note(
                "mode.refused",
                {
                    "controller": cid,
                    "from": old,
                    "to": ShadowMode.ACTIVE,
                    "reason": reason,
                    "actor": actor,
                    "at_attach": at_attach,
                    "outcome": outcome,
                    "findings": [f.as_dict() for f in check.findings],
                },
                step=step,
            )
            if actor in ("resume", "restore", "run_state"):
                lead = (
                    f"the run-state journal re-imposes 'active' on controller {cid!r}, "
                    f"and the current declarations no longer qualify it: attached at "
                    f"'active' it would have been {at_attach} at preflight. The "
                    f"{actor} is refused rather than resuming steering the run can no "
                    f"longer justify; the controller stays at {old!r}. "
                )
            else:
                lead = (
                    f"controller {cid!r} may not be promoted from {old!r} to 'active': "
                    f"a promotion is held to the eligibility attachment at 'active' "
                    f"requires, and attached there this controller would have been "
                    f"{at_attach} at preflight. It stays at {old!r}. "
                )
            raise ActuatorRefusal(
                lead + " ".join(f"[{f.code}] {f.detail}" for f in check.findings)
            )
        self._active_eligible.add(cid)
        if self.report is not None:
            for name, verdict in check.qualifications.items():
                self.report.qualifications.setdefault(name, verdict)

    # -- push signals -----------------------------------------------------

    def report_signal(self, name: str, value: float, step: int, **kw: Any) -> None:
        self.signals.report(name, value, step, **kw)
        self.bus.publish(
            EventType.EVAL_REPORT,
            step=step,
            payload={"signal": name, "value": value, "as_of_step": step, **kw},
        )

    # -- the control point ------------------------------------------------

    def control_point(
        self, frame: SignalFrame, *, event: str = EventType.STEP
    ) -> ControlOutcome:
        """decide -> package -> broadcast -> apply, on every rank.

        On the decision rank this is the whole cycle. On a follower the host calls
        :meth:`apply_package` with the broadcast package instead; both paths end in
        the *same* :meth:`apply_package` call, which is what makes decide-once-broadcast
        a substitution of the ``broadcast`` hook rather than a redesign.
        """
        package, staged = self.decide(frame, event=event)

        # Broadcast the decided package (the identity on one process). The round trip
        # is through the wire form, so a package that would not survive the collective
        # fails on one process instead of only across several.
        before = package.digest()
        raw = self.broadcast(package.as_dict(), decision_rank=self.decision_rank)
        package = DecisionPackage.from_dict(raw)
        if package.digest() != before:
            raise RuntimeError(
                "the broadcast hook mutated the staged package; decide-once-broadcast "
                "requires every rank to apply an identical decision"
            )
        return self.apply_package(package, staged=staged)

    def decide(
        self, frame: SignalFrame, *, event: str = EventType.STEP
    ) -> tuple[DecisionPackage, _StagedDecision]:
        """Run the whole sense->decide->stage pipeline on the decision rank.

        Nothing has touched the plant when this returns: the package is a proposal.
        """
        spec = event_spec(event)
        if not spec.mutable:
            raise ValueError(
                f"{event} is not a control point: decisions may only be staged on a "
                f"mutable event (Composer's FIT_END rule, event.py:137-139). Mutable "
                f"events are STEP, PRE_STEP, LOSS_READY, PHASE_CHANGE, EPOCH_BOUNDARY."
            )
        if self.rank != self.decision_rank:
            raise RuntimeError(
                f"control_point called on rank {self.rank} but the decision rank is "
                f"{self.decision_rank}. Controller code executes on exactly one rank; "
                f"what crosses ranks is the Decision, never the deciding. A "
                f"follower applies the broadcast package through apply_package()."
            )

        step = frame.step
        phase = frame.phase
        self.audit.note(
            "sensor.trace",
            {
                "frame_digest": frame_digest(frame),
                "phase": phase,
                "counters": dict(frame.counters),
                "signals": {
                    name: {
                        **value.as_dict(),
                        "staleness": frame.step - value.as_of_step,
                    }
                    for name, value in frame.signals.items()
                },
            },
            step=step,
        )
        self._maybe_phase_change(phase, step)

        # 1. Readback: the plant's values, not the kernel's memory of them.
        for name, value in frame.knobs.items():
            if name in self.graph.knobs:
                self.graph.knobs[name] = float(value)

        # 2. Decimation + mode gating.
        dormant: list[str] = []
        offers: dict[str, Any] = {}
        suppressed: list[tuple[str, str]] = []
        for b in self.bindings:
            if b.mode == ShadowMode.OFF:
                dormant.append(b.controller_id)
                continue
            offer = b.gate.offer(frame)
            offers[b.controller_id] = offer
            if not offer.due:
                dormant.append(b.controller_id)
                if offer.suppressed_by is not None:
                    suppressed.append((b.controller_id, offer.suppressed_by))
                    self._record_suppression(b, frame, offer)

        measurements, absent = self._measurements(frame)
        for name in absent:
            for b in self.bindings:
                if name in getattr(b.stage, "sensor_names", lambda: ())() and (
                    b.controller_id not in dormant
                ):
                    dormant.append(b.controller_id)
                    suppressed.append((b.controller_id, SuppressionCause.STALE_INPUT))
                    # A controller withheld because its declared input never arrived
                    # must leave a row. Without one, an eval worker that died is
                    # indistinguishable in the audit from a controller that decided
                    # nothing (suppressions are recorded).
                    self._record_suppression(
                        b,
                        frame,
                        _Offer(
                            SuppressionCause.STALE_INPUT,
                            f"declared input {name!r} was absent from the frame",
                        ),
                    )

        # 3. Decide, once. Cross-stage effects are gated by the emitting
        #    controller's rung, so a shadowed guardrail cannot derate a live PI.
        decision = self.graph.step(
            measurements,
            step=step,
            dormant=tuple(dormant),
            effect_gate=self._effect_allowed,
            verb_gate=self._verbs_live,
        )

        # 4. Stage everything; nothing has touched the plant yet.
        staged = self._stage(decision, frame, phase, offers)
        staged.suppressed = suppressed
        package = DecisionPackage(
            step=step,
            phase=phase,
            writes=self.knobs.staged(),
            verbs=tuple(staged.live_verbs),
            effects=tuple(dict(e) for e in decision.effects),
            decided_at_step=step,
            frame_digest=frame_digest(frame),
        )
        return package, staged

    def apply_package(
        self,
        package: DecisionPackage | Mapping[str, Any],
        *,
        staged: _StagedDecision | None = None,
        at_step: int | None = None,
        write_confirmation: str = "host",
    ) -> ControlOutcome:
        """Apply **exactly** this package. The follower entry point, and the barrier.

        Every rank runs this, including the decision rank: the writes applied are
        the package's, never the local staging list (a follower's is empty). Verbs
        past their TTL are dropped here and recorded ``confirmed: "expired"`` — an
        audited non-application, never a silent one. A host whose write is a
        returned scalar passes ``write_confirmation="inferred"``, because returning a
        scalar proposes the host value; only the next call's readback proves it landed.
        """
        if write_confirmation not in {"host", "inferred"}:
            raise ValueError(
                "write_confirmation must be 'host' or 'inferred', got "
                f"{write_confirmation!r}"
            )
        if not isinstance(package, DecisionPackage):
            package = DecisionPackage.from_dict(package)
        step = package.step if at_step is None else int(at_step)

        live_verbs: list[Verb] = []
        expired: list[Verb] = []
        for v in package.verbs:
            (expired if v.expired(step) else live_verbs).append(v)

        if package.decided_at_step > step:
            raise RuntimeError(
                f"package was decided at step {package.decided_at_step} and is being "
                f"applied at step {step}; a decision cannot precede itself"
            )
        lag = step - package.decided_at_step

        applied = self.knobs.apply_barrier(step=step, writes=package.writes)

        # Cross-stage effects are the third channel and cross the wire like the
        # other two. Re-applying the recorded post-state is idempotent, so this is
        # the same call on the rank that decided (where it is a no-op) and on every
        # rank that did not (where it is what stops their controller configuration
        # from diverging).
        reapplied = tuple(
            row for row in package.effects if self.graph.apply_effect_record(row)
        )

        # STEP is published before the after-events it caused: an echo that
        # precedes the thing it echoes is not an echo.
        graph_events = tuple(staged.graph_events) if staged else ()
        self.bus.publish(
            EventType.STEP,
            step=step,
            payload={
                "phase": package.phase,
                "applied": [w.as_dict() for w in applied],
                "verbs": [v.as_dict() for v in live_verbs],
                "expired": [v.as_dict() for v in expired],
                "effects": [dict(e) for e in package.effects],
                "dormant": list(staged.dormant) if staged else [],
                "held": list(staged.held) if staged else [],
                "frame_digest": package.frame_digest,
                "decided_at_step": package.decided_at_step,
                "lag_steps": lag,
            },
        )

        for write in applied:
            self.bus.publish(
                EventType.AFTER_KNOB_APPLY,
                step=step,
                payload={**write.as_dict(), "confirmed": write_confirmation},
            )
        for v in expired:
            self._expire_verb(v, step)
        if staged and (staged.shadow_writes or staged.shadow_verbs or staged.shadow_effects):
            self.bus.publish(
                EventType.AFTER_SHADOW_DECISION,
                step=step,
                payload={
                    "writes": [w.as_dict() for w in staged.shadow_writes],
                    "verbs": [v.as_dict() for v in staged.shadow_verbs],
                    "effects": [dict(e) for e in staged.shadow_effects],
                    "counterfactual": "open_loop",
                },
            )

        for ev in graph_events:
            self.audit.note(str(ev.get("kind", "graph.event")), dict(ev), step=step)

        # The run-scoped journal is updated at the barrier, outside the checkpoint:
        # a rollback discards the checkpoint's successors, and this is the state
        # that must survive that. Buffered, and skipped outright when nothing
        # changed — except when a guardrail latched, which is a safety transition.
        self.journal_run_state(durable=self._latched_this_tick(staged))

        return ControlOutcome(
            step=step,
            phase=package.phase,
            applied_writes=applied,
            shadow_writes=tuple(staged.shadow_writes) if staged else (),
            verbs=tuple(live_verbs),
            shadow_verbs=tuple(staged.shadow_verbs) if staged else (),
            expired_verbs=tuple(expired),
            records=tuple(staged.records) if staged else (),
            dormant=tuple(staged.dormant) if staged else (),
            held=tuple(staged.held) if staged else (),
            suppressed=tuple(staged.suppressed) if staged else (),
            graph_events=tuple(dict(e) for e in graph_events),
            effects=package.effects,
            reapplied_effects=reapplied,
            lag_steps=lag,
            seq_by_verb={verb: refs[0][0] for verb, refs in self._verb_refs.items()},
        )

    def _latched_this_tick(self, staged: _StagedDecision | None) -> bool:
        """Did any guardrail latch on this tick? A latch is run-scoped *and* safety
        state, so it is the one barrier write that is always synced."""
        if staged is None:
            return False
        for r in staged.records:
            if r.internal.get("latched") and not self._latched.get(r.controller_id):
                self._latched[r.controller_id] = True
                return True
        return False

    def _expire_verb(self, v: Verb, step: int) -> None:
        """A verb the barrier reached too late. Recorded, never dropped."""
        spec = verb_spec(v.kind)
        self.bus.publish(
            spec.after_event,
            step=step,
            payload={
                "verb": v.as_dict(),
                "ok": False,
                "confirmed": SuppressionCause.EXPIRED,
                "error": (
                    f"decided at step {v.requested_at_step} with valid_until_step="
                    f"{v.valid_until_step}; the barrier reached it at step {step}"
                ),
            },
        )
        ref = self._take_verb_ref(v)
        if ref is not None:
            seq, verb_index = ref
            self.audit.patch_outcome(
                seq,
                verb_index=verb_index,
                applied_at_step=None,
                confirmed=SuppressionCause.EXPIRED,
                after_events=[spec.after_event],
                ok=False,
                error="verb expired before the barrier",
            )

    def _verbs_live(self, stage_id: str) -> bool:
        """A stage's verbs reach the plant on ``guard`` and ``active`` (fails closed for
        a stage with no binding, as :meth:`_effect_allowed` does)."""
        b = self._by_id.get(stage_id)
        return b is not None and b.verbs_live()

    def _effect_allowed(self, effect: Any) -> bool:
        """Cross-stage effects follow the *write* rung, not the verb rung.

        A derate, a retarget and a retune are writes into another controller's
        configuration: no host confirmation, no latency class, no after-event. So
        ``guard`` — "verbs live, writes shadowed" — withholds them, and ``shadow``
        certainly does.

        **Fails closed.** An effect whose source is not a bound controller has no
        rung to consult, and an ungoverned write is exactly what this gate exists to
        prevent; failing open would have made any future unbound emitter silently
        exempt from the ladder. There are none in a loader-built assembly, so this
        withholds nothing today — it just cannot become a hole later.
        """
        source = getattr(effect, "source", "")
        b = self._by_id.get(source)
        if b is None:
            logger.warning(
                "withholding a %r effect from unbound source %r: no controller "
                "binding, therefore no rung on the ladder to authorize it",
                getattr(effect, "kind", "?"),
                source,
            )
            return False
        return b.writes_live()

    # -- verb confirmation ------------------------------------------------

    def confirm_verb(
        self,
        v: Verb,
        *,
        ok: bool = True,
        applied_at_step: int | None = None,
        confirmed: str = "host",
        error: str | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        """The host applied (or refused) a verb; fire its after-event and patch the
        record's outcome. The after-event fires *after* the host confirms, never when
        the decision was made — that distinction is the whole point of an after-event
        (fastai's ``after_cancel_*``, generalized)."""
        spec = verb_spec(v.kind)
        self.bus.publish(
            spec.after_event,
            step=applied_at_step if applied_at_step is not None else v.requested_at_step,
            payload={
                "verb": v.as_dict(),
                "ok": ok,
                "confirmed": confirmed,
                "error": error,
                **dict(payload or {}),
            },
        )
        ref = self._take_verb_ref(v)
        if ref is not None:
            seq, verb_index = ref
            self.audit.patch_outcome(
                seq,
                verb_index=verb_index,
                applied_at_step=applied_at_step,
                confirmed=confirmed,
                after_events=[spec.after_event],
                ok=ok,
                error=error,
            )

    # -- internals ---------------------------------------------------------

    def _maybe_phase_change(self, phase: str | None, step: int) -> None:
        if phase != self._last_phase:
            if self._last_phase is not None:
                payload = {"from": self._last_phase, "to": phase, "step": step}
                self.bus.publish(EventType.PHASE_CHANGE, step=step, payload=payload)
                self.audit.note("phase.change", payload, step=step)
            self._last_phase = phase

    def _measurements(self, frame: SignalFrame) -> tuple[dict[str, float], list[str]]:
        """The graph's sensor dict, plus the names the frame could not supply.

        A push signal that has never been reported is *absent*, not zero. Filling it
        with a plausible number is how a controller ends up steering on a value
        nobody measured.
        """
        values = frame.measurements()
        absent: list[str] = []
        for name in self.graph.required_sensors():
            if name not in values:
                absent.append(name)
                values[name] = 0.0
        return values, absent

    def _record_suppression(self, b: ControllerBinding, frame: SignalFrame, offer: Any) -> None:
        record = DecisionRecord(
            run_id=self.run_id,
            branch_id=self.audit.branch_id,
            step_decided=frame.step,
            controller_id=b.controller_id,
            controller_version=b.version,
            mode=b.mode,
            inputs=self._inputs_for(b, frame),
            internal={},
            writes=(),
            verbs=(),
            suppressed_by=offer.suppressed_by,
            cause=offer.detail,
            state_digest=DecisionRecord.digest(_safe_state(b.stage)),
            controller_state=self.controller_state,
        )
        self.audit.append(record)
        self.bus.publish(
            EventType.SUPPRESSED,
            step=frame.step,
            payload={
                "controller": b.controller_id,
                "cause": offer.suppressed_by,
                "detail": offer.detail,
            },
        )

    def _inputs_for(self, b: ControllerBinding, frame: SignalFrame) -> tuple[RecordInput, ...]:
        names: list[str] = [s.name for s in b.subscription.inputs]
        if not names:
            names = list(getattr(b.stage, "sensor_names", lambda: ())())
        out = []
        for name in names:
            sv = frame.signals.get(name)
            if sv is None:
                continue
            out.append(
                RecordInput(name, sv.value, sv.as_of_step, frame.step - sv.as_of_step)
            )
        return tuple(out)

    def _stage(
        self,
        decision: Any,
        frame: SignalFrame,
        phase: str | None,
        offers: Mapping[str, Any],
    ) -> _StagedDecision:
        step = frame.step
        counters = dict(frame.counters)
        by_stage = {r.get("stage"): r for r in decision.records}
        verbs_by_controller = _attribute_verbs(decision)
        effects_by_controller: dict[str, list[Mapping[str, Any]]] = {}
        for row in decision.effects:
            effects_by_controller.setdefault(str(row.get("source", "")), []).append(row)

        out = _StagedDecision(
            graph_events=tuple(dict(e) for e in decision.events),
            dormant=tuple(decision.dormant_stages),
            held=tuple(decision.held_stages),
        )
        self._prune_verb_seq(step)

        for b in self.bindings:
            record = by_stage.get(b.controller_id)
            effects = tuple(effects_by_controller.pop(b.controller_id, ()))
            if record is None or record.get("dormant") or record.get("held"):
                continue

            writes: list[WriteProvenance] = []
            write_cause: str | None = None
            knob_names = tuple(
                getattr(b.stage, "write_knobs", lambda: ())()
            ) or (() if getattr(b.stage, "knob", None) is None else (b.stage.knob,))
            for knob in knob_names:
                if knob not in decision.knobs or knob not in self.knobs.names:
                    continue
                requested = float(decision.knobs[knob])
                admit, cause = b.anti.admit_write(knob, step=step, counters=counters)
                mode = "active" if (b.writes_live() and admit) else "shadow"
                prov = self.knobs.stage(
                    knob,
                    requested,
                    controller=b.controller_id,
                    phase=phase,
                    deadband=b.write_deadband,
                    mode=mode,
                    current=float(frame.knobs.get(knob, self.graph.knobs.get(knob, 0.0))),
                )
                if prov.suppressed_by is None and not admit:
                    prov = _with_cause(prov, cause)
                    write_cause = cause
                elif prov.suppressed_by is None and not b.writes_live():
                    prov = _with_cause(prov, _mode_cause(b.mode))
                if mode == "active" and prov.suppressed_by is None:
                    b.anti.note_write_actuation(knob, step=step, counters=counters)
                else:
                    out.shadow_writes.append(prov)
                writes.append(prov)

            emitted = verbs_by_controller.get(b.controller_id, ())
            controller_verbs: list[Verb] = []
            verb_causes: list[str] = []
            for kind in _declared_verb_kinds(emitted):
                admit, cause = b.anti.admit_verb(kind, step=step, counters=counters)
                params = _verb_params(kind, record)
                if kind == VerbKind.ROLLBACK and admit and b.verbs_live():
                    kind, admit, cause, params = self._rollback_budget(
                        b, step, params, record
                    )
                # Declaration is checked *after* the budget may have rewritten the
                # verb: a guardrail declaring only 'rollback' must not emit a 'halt'
                # nobody declared and preflight never matched against the host.
                if kind not in b.verbs:
                    logger.warning(
                        "controller %s would emit verb %r it did not declare; dropping",
                        b.controller_id,
                        kind,
                    )
                    verb_causes.append(SuppressionCause.NOT_OWNER)
                    continue
                v = verb(
                    kind,
                    controller=b.controller_id,
                    step=step,
                    latency=self._verb_latency(kind),
                    valid_until_step=(
                        None if b.verb_ttl_steps is None else step + int(b.verb_ttl_steps)
                    ),
                    **params,
                )
                controller_verbs.append(v)
                if admit and b.verbs_live():
                    out.live_verbs.append(v)
                    b.anti.note_verb_actuation(kind, step=step, counters=counters)
                else:
                    out.shadow_verbs.append(v)
                    verb_causes.append(
                        cause
                        if cause is not None
                        else (
                            SuppressionCause.PATIENCE
                            if b.verbs_live()
                            else _mode_cause(b.mode)
                        )
                    )
            for kind in set(b.verbs) - set(_declared_verb_kinds(emitted)):
                b.anti.tick_without(kind)

            withheld_effects = [e for e in effects if not e.get("applied")]
            out.shadow_effects.extend(withheld_effects)

            # The recorded cause is the one that was actually computed, never a
            # hardcoded guess: a guess would record "patience" for a rollback held
            # by the run-scoped budget.
            suppressed_by = None
            suppressed_write = next(
                (write for write in writes if write.suppressed_by is not None), None
            )
            if suppressed_write is not None:
                suppressed_by = suppressed_write.suppressed_by
            elif write_cause is not None:
                suppressed_by = write_cause
            elif verb_causes and not any(v in out.live_verbs for v in controller_verbs):
                suppressed_by = verb_causes[0]
            elif withheld_effects and not writes and not out.live_verbs:
                suppressed_by = _mode_cause(b.mode)

            dr = DecisionRecord(
                run_id=self.run_id,
                branch_id=self.audit.branch_id,
                step_decided=step,
                controller_id=b.controller_id,
                controller_version=b.version,
                mode=b.mode,
                inputs=self._inputs_for(b, frame),
                internal=_internal_of(record),
                writes=tuple(writes),
                verbs=tuple(controller_verbs),
                effects=effects,
                suppressed_by=suppressed_by,
                cause=_cause_of(record),
                state_digest=DecisionRecord.digest(_safe_state(b.stage)),
                controller_state=self.controller_state,
            )
            self.audit.append(dr)
            out.records.append(dr)
            for verb_index, v in enumerate(controller_verbs):
                self._verb_refs.setdefault(v, []).append((dr.seq, verb_index))

        # The kernel's own responses (non-finite escalation) are never shadowable.
        for kind in _declared_verb_kinds(verbs_by_controller.get(GRAPH_CONTROLLER, ())):
            v = verb(
                kind,
                controller=GRAPH_CONTROLLER,
                step=step,
                latency=self._verb_latency(kind),
                **({"reason": "kernel safety response"} if kind == VerbKind.HALT else {}),
            )
            out.live_verbs.append(v)
            dr = DecisionRecord(
                run_id=self.run_id,
                branch_id=self.audit.branch_id,
                step_decided=step,
                controller_id=GRAPH_CONTROLLER,
                controller_version=str(CONTRACT_VERSION),
                mode=ShadowMode.ACTIVE,
                inputs=(),
                internal={
                    "held_stages": list(decision.held_stages),
                    "non_finite": list(decision.non_finite),
                },
                writes=(),
                verbs=(v,),
                effects=tuple(effects_by_controller.pop(GRAPH_CONTROLLER, ())),
                cause="kernel safety response: held stages control nothing",
                state_digest="",
            )
            self.audit.append(dr)
            out.records.append(dr)
            self._verb_refs.setdefault(v, []).append((dr.seq, 0))
        return out

    def _take_verb_ref(self, verb: Verb) -> tuple[int, int] | None:
        refs = self._verb_refs.get(verb)
        if not refs:
            return None
        ref = refs.pop(0)
        if not refs:
            self._verb_refs.pop(verb, None)
        return ref

    def _prune_verb_seq(self, step: int, *, window: int = 4096) -> None:
        """Keep the verb->seq map bounded without dropping in-flight verbs.

        Clearing it every control point would make a verb confirmed after the next
        tick (the two verbs the AHC classes ``async``) silently fail to patch its
        outcome.
        """
        if len(self._verb_refs) <= window:
            return
        self._verb_refs = {
            verb: refs
            for verb, refs in self._verb_refs.items()
            if step - verb.requested_at_step <= window
        }

    def _rollback_budget(
        self,
        b: ControllerBinding,
        step: int,
        params: Mapping[str, Any],
        record: Mapping[str, Any],
    ) -> tuple[str, bool, str | None, dict[str, Any]]:
        """Apply the run-scoped rollback budget. Returns ``(kind, admit, cause, params)``."""
        policy = self.rollback_policy
        params = dict(params)
        if self.rollback_history:
            # A rewound step is *inside* the window by construction, so a negative
            # delta counts as "too soon" rather than as elapsed time.
            since = step - self.rollback_history[-1]
            if since < policy.cooldown_steps:
                return VerbKind.ROLLBACK, False, SuppressionCause.COOLDOWN, params
        if len(self.rollback_history) >= policy.max_rollbacks:
            # Rolling back to a checkpoint that contains the problem is a loop, not
            # a recovery. Escalate to the terminal verb and say why.
            return (
                VerbKind.HALT,
                True,
                None,
                {
                    "reason": (
                        f"rollback budget exhausted ({len(self.rollback_history)} of "
                        f"{policy.max_rollbacks}); the last rollback did not clear "
                        f"{record.get('reason') or 'the breach'}"
                    )
                },
            )
        self.rollback_history.append(step)
        return VerbKind.ROLLBACK, True, None, params

    def _verb_latency(self, kind: str) -> str:
        if self.capabilities is not None:
            offered = self.capabilities.verb_latency(kind)
            if offered is not None:
                return offered
        return verb_spec(kind).default_latency

    # -- persistence -------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        """``(id, version, state)`` triples in attach order.

        Composer's exact rationale: "Store as list to preserve order in which
        algorithms were applied" (``state.py:1043-1045``). Restore order is attach
        order, so a graph whose stages feed each other restores consistently.
        """
        return {
            "contract_v": CONTRACT_VERSION,
            "run_id": self.run_id,
            "graph": self.graph.state_dict(),
            "controllers": [
                [b.controller_id, b.version, b.state_dict()] for b in self.bindings
            ],
            "knobs": self.knobs.state_dict(),
            "signals": self.signals.state_dict(),
            "audit": self.audit.state_dict(),
            "rollback_history": list(self.rollback_history),
            "phases": self.phases.state_dict() if self.phases is not None else None,
            "last_phase": self._last_phase,
        }

    def validate_state_dict(self, d: Mapping[str, Any]) -> None:
        """Every check :meth:`load_state_dict` makes, with nothing mutated.

        The rollback path is two-phase — validate everything, *then* restore
        everything — because the alternative is exactly the half-restored control
        system the docstrings promise cannot exist: a check failing mid-restore
        would leave the plant rewound to step 800, some stages at 800, others at
        900, and knobs at 800.
        """
        if d.get("contract_v") != CONTRACT_VERSION:
            raise ValueError(
                f"kernel state contract_v={d.get('contract_v')!r} != {CONTRACT_VERSION}; "
                f"refusing to load a mismatched checkpoint"
            )
        declared = {cid for cid, _, _ in d["controllers"]}
        attached = set(self._by_id)
        if declared != attached:
            raise ValueError(
                f"checkpoint controllers {sorted(declared)} do not match the attached "
                f"set {sorted(attached)}; refusing to resume a different control system"
            )
        for cid, version, _state in d["controllers"]:
            b = self._by_id[cid]
            if b.version != version:
                raise ValueError(
                    f"controller {cid!r} version mismatch: checkpoint {version!r}, "
                    f"attached {b.version!r}"
                )
        if "knobs" not in d or "values" not in d.get("knobs", {}):
            raise ValueError(
                "kernel state is missing the knob 'values' block; refusing to load a "
                "checkpoint that would silently reset every actuator"
            )
        self.graph.validate_state_dict(d["graph"])

    def load_state_dict(self, d: Mapping[str, Any], *, preserve_audit: bool = False) -> None:
        """Restore kernel state, run-scoped state excepted.

        ``preserve_audit=True`` is the **rollback** path: control state rewinds but
        the audit does not. The log is append-only forever and ``seq`` continues
        monotonically across a rollback — rewinding it would let a run overwrite its
        own history, which is precisely what forking a branch exists to avoid.
        A fresh *resume* wants the opposite (continue the checkpointed log), which is
        the default.

        Either way the state named in :mod:`actuator.contract.runscope` as
        ``run_scoped`` is captured before the restore and re-imposed after it, so a
        rollback cannot un-latch a permanent tripwire, cannot reset the oscillation
        detector and cannot silently demote a promoted controller.
        """
        self.validate_state_dict(d)
        keep = self.run_state()

        self.graph.load_state_dict(d["graph"])
        for cid, _version, state in d["controllers"]:
            self._by_id[cid].load_state_dict(state, with_mode=False)
        self.knobs.load_state_dict(d["knobs"])
        self.signals.load_state_dict(d.get("signals", {}))
        if not preserve_audit:
            self.audit.load_state_dict(d["audit"])
            self.bus.branch_id = self.audit.branch_id
        if self.phases is not None and d.get("phases"):
            self.phases.load_state_dict(d["phases"])
        self._last_phase = d.get("last_phase")

        self.restore_run_state(keep, actor="restore", step=int(d["graph"].get("step", 0)))

    # -- run scope ---------------------------------------------------------

    def run_state(self) -> dict[str, Any]:
        """The run-scoped half of the control system (:mod:`actuator.contract.runscope`)."""
        guardrails: dict[str, dict[str, Any]] = {}
        for b in self.bindings:
            node = getattr(b.stage, "node", None)
            if not hasattr(node, "latched") or not hasattr(node, "oscillations"):
                continue
            state = node.state_dict()
            keep = {k: state[k] for k in GUARDRAIL_RUN_SCOPED if k in state}
            config = getattr(node, "config", None)
            latch = getattr(getattr(config, "latch", None), "value", None)
            if latch == "permanent":
                keep["latched"] = state.get("latched", False)
            guardrails[b.controller_id] = keep
        return {
            "run_id": self.run_id,
            "rollback_history": list(self.rollback_history),
            "modes": {b.controller_id: b.mode for b in self.bindings},
            "graph_holds": self.graph.hold_state(),
            "guardrails": guardrails,
            # The branch, not the seq: the log's own position is already durable in
            # the JSONL file (``JsonlWriter.high_water_seq``) and in the checkpoint,
            # and putting a number that changes on *every* barrier in here would
            # make every barrier a journal write — defeating the skip-when-unchanged
            # policy the whole durability tier rests on.
            "audit": {"branch_id": self.audit.branch_id},
        }

    def restore_run_state(
        self, payload: Mapping[str, Any], *, actor: str = "run_state", step: int = 0
    ) -> None:
        """Re-impose run-scoped state over whatever a restore just wrote.

        A mode that genuinely changes here goes through :meth:`set_mode`, so it
        lands in the audit and on the bus as a ``MODE_CHANGE``. A governance action
        that happens silently is the failure audited mode changes exist to prevent.

        **Guardrail state first, modes last.** A journaled promotion into
        ``active`` is re-evaluated by :meth:`set_mode` and refused if the current
        declarations no longer qualify it, which aborts the restore (fail closed).
        Restoring latches and counters before that point means no refusal can
        leave a permanent latch disarmed in memory.
        """
        if not payload:
            return
        self.rollback_history = list(payload.get("rollback_history", self.rollback_history))
        self.graph.load_hold_state(payload.get("graph_holds", {}))
        for cid, keep in dict(payload.get("guardrails", {})).items():
            b = self._by_id.get(cid)
            node = getattr(getattr(b, "stage", None), "node", None)
            if node is None or not keep:
                continue
            state = node.state_dict()
            state.update(keep)
            node.load_state_dict(state)
        for cid, mode in dict(payload.get("modes", {})).items():
            b = self._by_id.get(cid)
            if b is None or b.mode == mode:
                continue
            self.set_mode(
                cid,
                mode,
                reason="run-scoped state is authoritative over a checkpoint restore",
                actor=actor,
                step=step,
                carry_state=True,
            )

    def journal_run_state(self, *, durable: bool = False) -> bool:
        """Persist the run-scoped half.

        Called at every barrier (buffered, skipped when nothing changed) and with
        ``durable=True`` on the transitions whose loss would be a safety problem:
        a guardrail latch, a mode change, a rollback, a checkpoint, run end.

        **Nothing is written before the run starts.** Until :meth:`run_start` there
        is no run-scoped state to protect, and the journal on disk may belong to
        the run this session is about to resume: the resumed build's preflight cap
        is a mode change, and writing it here would replace the journal before
        :meth:`adopt_run_state` reads it, so a permanent latch would come back
        disarmed and an operator's promotion would revert. The first barrier after
        the start writes the state the session actually holds.
        """
        if self.run_journal is None or not self._started:
            return False
        return self.run_journal.write(self.run_state(), durable=durable)

    def adopt_run_state(self) -> bool:
        """Resume path: take run-scoped state from the journal, not the checkpoint."""
        if self.run_journal is None:
            return False
        payload = self.run_journal.read()
        if not payload or payload.get("run_id") != self.run_id:
            return False
        self.restore_run_state(payload, actor="resume")
        return True

    def digest(self) -> str:
        payload = json.dumps(self.state_dict(), sort_keys=True, default=repr)
        return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _package_digest(package: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(package, sort_keys=True, default=str).encode()
    ).hexdigest()


def _worst_case_response(b: ControllerBinding) -> int | None:
    """Steps from first breach to an actuated verb, with the debounces composed.

    ``halt_patience`` counts breaching *checks*, and a check only happens on an
    offered tick; the subscription's ``patience`` counts offered ticks on which the
    intent held; ``cadence`` multiplies both. Nothing in a recipe shows the product,
    which is the whole problem.
    """
    node = getattr(b.stage, "node", None)
    config = getattr(node, "config", None)
    inner = getattr(config, "halt_patience", None)
    if inner is None:
        return None
    return int((int(inner) + int(b.subscription.patience) - 1) * b.subscription.cadence.n)


def _safe_state(stage: Any) -> dict[str, Any]:
    state = getattr(stage, "state_dict", None)
    if state is None:  # pragma: no cover - every shipped stage has one
        return {}
    return dict(state())


def _mode_cause(mode: str) -> str:
    """The suppression cause a rung implies: shadow, guard_mode or off."""
    if mode == ShadowMode.SHADOW:
        return SuppressionCause.SHADOW
    if mode == ShadowMode.GUARD:
        return SuppressionCause.GUARD_MODE
    if mode == ShadowMode.OFF:
        return SuppressionCause.OFF
    return SuppressionCause.SHADOW


def _with_cause(prov: WriteProvenance, cause: str | None) -> WriteProvenance:
    if cause is None:
        return prov
    return WriteProvenance(
        knob=prov.knob,
        controller=prov.controller,
        current=prov.current,
        requested=prov.requested,
        slewed=prov.slewed,
        clamped=prov.clamped,
        applied=prov.current,
        suppressed_by=cause,
        phase=prov.phase,
        mode=prov.mode,
    )


def _internal_of(record: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in record.items() if k not in ("stage", "kind")}


def _cause_of(record: Mapping[str, Any]) -> str:
    kind = record.get("kind")
    if kind == "guardrail":
        reason = record.get("reason") or "clean"
        return f"{record.get('state')}: {reason}"
    if kind == "pi":
        return (
            f"error {record.get('error', 0.0):+.4g} vs setpoint "
            f"{record.get('setpoint', 0.0):.4g}"
        )
    if kind == "tuner":
        if record.get("retuned"):
            return "SIMC retune authorized by the plant-ID gate"
        return "no retune this tick"
    if kind == "exciter":
        return "PRBS excitation window" if record.get("active") else "exciter idle"
    if kind == "cascade":
        return f"outer error {record.get('outer_error', 0.0):+.4g}"
    return kind or ""


def _attribute_verbs(decision: Any) -> dict[str, tuple[str, ...]]:
    """Map the graph's flat verb tuple back onto the stages that raised them.

    ``GraphDecision.verbs`` is deliberately a flat set (the graph does not know
    about controllers), but a DecisionRecord without an author is not an audit.
    Guardrail stages, Pack stages (``emitted_verbs``) and the graph's own non-finite
    escalation are the verb emitters, and each says so in its record or event, so
    the attribution is total; anything unattributable is charged to the kernel
    rather than dropped.
    """
    out: dict[str, list[str]] = {}
    claimed: set[str] = set()
    for record in decision.records:
        sid = record.get("stage")
        for kind in _declared_verb_kinds(record.get("emitted_verbs", ())):
            out.setdefault(sid, []).append(kind)
            claimed.add(kind)
        if record.get("kind") != "guardrail":
            continue
        if record.get("should_rollback"):
            out.setdefault(sid, []).append(VerbKind.ROLLBACK)
            claimed.add(VerbKind.ROLLBACK)
        elif record.get("should_halt"):
            out.setdefault(sid, []).append(VerbKind.HALT)
            claimed.add(VerbKind.HALT)
    for ev in decision.events:
        if ev.get("kind") == "sensor.non_finite_escalated":
            out.setdefault(GRAPH_CONTROLLER, []).append(VerbKind.HALT)
            claimed.add(VerbKind.HALT)
    for v in decision.verbs:
        if v not in claimed:
            out.setdefault(GRAPH_CONTROLLER, []).append(v)
    return {k: tuple(dict.fromkeys(v)) for k, v in out.items()}


def _declared_verb_kinds(kinds: Sequence[str]) -> tuple[str, ...]:
    """Keep only kinds that are in the declared verb set; drop the rest loudly."""
    out = []
    for kind in kinds:
        if kind in VERB_SPECS:
            out.append(kind)
        else:
            logger.warning("graph raised undeclared verb %r; dropping", kind)
    return tuple(out)


def _verb_params(kind: str, record: Mapping[str, Any]) -> dict[str, Any]:
    if kind == VerbKind.HALT:
        return {"reason": str(record.get("reason") or "guardrail breach")}
    if kind == VerbKind.ROLLBACK:
        return {
            "ckpt": "latest_good",
            "fork": True,
            "reason": str(record.get("reason") or "guardrail escalation"),
        }
    return {}


def make_binding(
    controller_id: str,
    stage: Any,
    *,
    mode: str = ShadowMode.SHADOW,
    subscription: Subscription | None = None,
    writes: Sequence[str] = (),
    verbs: Sequence[str] = (),
    inputs: Sequence[InputSpec] = (),
    required_events: Sequence[str] = (),
    required_latency: Mapping[str, str] | None = None,
    required_on_load: bool = False,
    verb_ttl_steps: int | None = None,
) -> ControllerBinding:
    """The one binding constructor — and therefore where qualification is decided.

    ``inputs`` defaults to the stage's own ``sensor_names()``, exactly as the loader
    backfills it. It has to: preflight checks sensor qualification (an unqualified
    sensor cannot authorize active mode) by iterating the binding's declared inputs, so
    a binding built with none would have nothing to iterate and an **active**
    controller steering on an **unqualified** sensor would produce a clean preflight
    report. Adapters that are not recipe-driven build their bindings here; the check
    has to live here too.
    """
    if subscription is None:
        declared = tuple(inputs)
        if not declared:
            names = getattr(stage, "sensor_names", None)
            if callable(names):
                declared = tuple(InputSpec(n) for n in names())
        subscription = Subscription(controller_id, inputs=declared)
    knob = getattr(stage, "knob", None)
    return ControllerBinding(
        controller_id=controller_id,
        stage=stage,
        subscription=subscription,
        mode=mode,
        writes=tuple(writes) if writes else ((knob,) if knob else ()),
        verbs=tuple(verbs),
        required_events=tuple(required_events),
        required_latency=dict(required_latency or {}),
        required_on_load=required_on_load,
        verb_ttl_steps=verb_ttl_steps,
    )
