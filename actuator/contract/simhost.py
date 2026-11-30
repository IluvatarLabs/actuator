"""SimulatedPlantHost — the reference AHC host, and the conformance battery's plant.

Every claim the contract makes has to be demonstrable on *some* host before it is
demonstrable on a trainer. This is that host: an FOPDT plant that "trains" — it
advances one tick per optimizer step, emits the full event set, exposes declared
signals and knobs, honours every verb against its own saved states, and can be
told to misbehave on schedule.

It is a first-class ``HostAdapter``, not a mock. It declares capabilities like any
other host, it owns its plant (the kernel never touches ``self.plant`` except
through a declared knob accessor), and it fails preflight for the same reasons a
real host would. The conformance battery that passes here is the acceptance
test the TRL adapter runs too.

Verb semantics on this host, all declared in :meth:`capabilities`:

============================  ==============================================
``skip_step`` (sync)          the plant does not advance this tick; the knob
                              value still applies (grads computed, step skipped)
``skip_batch`` (sync)         this tick's sample is discarded: the plant advances
                              with ``u = 0``
``pause_subprocess``          the loop quiesces — control points keep running and
                              verbs keep landing, the plant does not advance —
                              until a watchdog expires, then ``AFTER_RESUME``
                              fires. Interactive Training 2's
                              gate-with-drain
                              (``yuntian-group/interactive-training``,
                              tag ``v2.0.2``)
``halt``                      finish this step, emit ``RUN_END``, stop
``rollback(ckpt, fork)``      restore a saved plant state + the paired kernel
                              state, fork the audit branch
``request_eval(probe)``       schedules a push signal ``eval_latency`` steps out
``save_checkpoint(tag)``      snapshot plant + kernel state, write the manifest
============================  ==============================================

Stdlib only.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.contract._sim import FaultInjector, FOPDTPlant
from actuator.contract.checkpoint import (
    CheckpointPairError,
    CheckpointStore,
    RequiredControllerMissing,
    rollback,
)
from actuator.contract.events import EventType
from actuator.contract.host import ControlOutcome, HostCapabilities, reconcile_steps
from actuator.contract.knobs import KnobSpec
from actuator.contract.signals import SignalFrame, SignalSpec
from actuator.contract.verbs import LatencyClass, Verb, VerbKind

logger = logging.getLogger(__name__)

__all__ = ["PlantState", "SimRunResult", "SimulatedPlantHost"]


def _rng_to_json(state: tuple) -> list:
    """``random.Random.getstate()`` is JSON-able once its big ints become strings."""
    version, internal, gauss_next = state
    return [version, [str(v) for v in internal], gauss_next]


def _rng_from_json(payload: list) -> tuple:
    version, internal, gauss_next = payload
    return (version, tuple(int(v) for v in internal), gauss_next)


@dataclass
class PlantState:
    """Everything the host would have to reload to resume — its 'model + optimizer'."""

    y: float
    t: int
    step: int
    knobs: dict[str, float]
    best_quality: float
    rng_state: Any = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "y": self.y,
            "t": self.t,
            "step": self.step,
            "knobs": dict(self.knobs),
            "best_quality": self.best_quality,
            "rng_state": self.rng_state,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PlantState:
        return cls(
            y=float(d["y"]),
            t=int(d["t"]),
            step=int(d["step"]),
            knobs=dict(d["knobs"]),
            best_quality=float(d["best_quality"]),
            rng_state=d.get("rng_state"),
        )


@dataclass
class SimRunResult:
    steps: int
    status: str
    halted_at: int | None = None
    verbs: list[str] = field(default_factory=list)
    rollbacks: list[dict] = field(default_factory=list)
    checkpoints: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)


class SimulatedPlantHost:
    """An FOPDT plant hosted through the AHC."""

    def __init__(
        self,
        *,
        plant: FOPDTPlant,
        signals: Mapping[str, Callable[[SimulatedPlantHost, int], float]],
        knob: str = "loss.kl_weight",
        knob_spec: KnobSpec | None = None,
        signal_specs: Sequence[SignalSpec] = (),
        faults: Sequence[Any] = (),
        checkpoint_dir: str | Path | None = None,
        eval_latency_steps: int = 10,
        host_id: str = "simulated-plant",
        events: Sequence[str] | None = None,
        verbs: Mapping[str, str] | None = None,
        tokens_per_step: int = 4096,
        samples_per_step: int = 8,
        seconds_per_step: float = 0.25,
        auto_checkpoint_every: int | None = None,
    ) -> None:
        self.plant = plant
        self.signal_fns = dict(signals)
        self.knob_name = knob
        self.faults = FaultInjector(faults)
        self.eval_latency_steps = int(eval_latency_steps)
        self.host_id = host_id
        self.tokens_per_step = tokens_per_step
        self.samples_per_step = samples_per_step
        self.seconds_per_step = seconds_per_step
        self.auto_checkpoint_every = auto_checkpoint_every

        self._knob_values: dict[str, float] = {}
        self._knob_specs: list[KnobSpec] = []
        if knob_spec is not None:
            self.declare_knob(knob_spec)
        self._signal_specs = tuple(signal_specs)

        self.store = CheckpointStore(checkpoint_dir) if checkpoint_dir else None
        self._plant_states: dict[str, PlantState] = {}
        self._latest_good: str | None = None
        self._pending_evals: list[tuple[int, str]] = []
        self._paused_until: int | None = None
        self._rolled_back = False
        self.step = 0
        self.best_quality = 0.0
        self.applied_verbs: list[Verb] = []
        self._session: Any = None

    # -- declaration -------------------------------------------------------

    def declare_knob(self, spec: KnobSpec) -> KnobSpec:
        """Bind a knob to this host by accessor — Interactive Training 2's registration shape.

        The kernel writes through ``set`` at the barrier and reads back through
        ``get``; it never reaches into the plant. That is what makes the same
        ``KnobSpec`` work for a trainer whose setter pokes an optimizer group.
        """
        self._knob_values.setdefault(spec.name, spec.default)
        bound = spec.bound(
            get=lambda name=spec.name: self._knob_values[name],
            set=lambda v, name=spec.name: self._knob_values.__setitem__(name, float(v)),
        )
        self._knob_specs.append(bound)
        return bound

    def knob_specs(self) -> tuple[KnobSpec, ...]:
        return tuple(self._knob_specs)

    def capabilities(self) -> HostCapabilities:
        return HostCapabilities(
            host_id=self.host_id,
            events=frozenset(
                {
                    EventType.RUN_START,
                    EventType.STEP,
                    EventType.RUN_END,
                    EventType.PRE_STEP,
                    EventType.LOSS_READY,
                    EventType.EVAL_REPORT,
                    EventType.CKPT_SAVED,
                    EventType.PHASE_CHANGE,
                }
            ),
            verbs={
                VerbKind.SKIP_STEP: LatencyClass.SYNC_THIS_STEP,
                # Declared sync-this-step because that is what it *is* here: the
                # flag is consumed by the same ``_apply`` call that set it. Declared
                # next-step and confirmed at ``step + 1`` while acting on ``step``,
                # it would put an after-event before its own STEP and make the
                # audit name the wrong step. The latency contract is the AHC's
                # flagship honesty mechanism; the reference host has to obey it.
                VerbKind.SKIP_BATCH: LatencyClass.SYNC_THIS_STEP,
                VerbKind.PAUSE_SUBPROCESS: LatencyClass.NEXT_STEP,
                VerbKind.HALT: LatencyClass.NEXT_STEP,
                VerbKind.ROLLBACK: LatencyClass.NEXT_STEP,
                VerbKind.REQUEST_EVAL: LatencyClass.ASYNC,
                VerbKind.SAVE_CHECKPOINT: LatencyClass.ASYNC,
            },
            signals=self._signal_specs,
            knobs=tuple(self._knob_specs),
            checkpoint="paired" if self.store is not None else "none",
            run_dir=str(self.store.root) if self.store is not None else None,
            counters=frozenset({"samples", "tokens", "wall_s"}),
            world_size=1,
            decision_rank=0,
            transport="T1",
        )

    def bind(self, session: Any) -> None:
        self._session = session

    # -- HostDriver: the public surface the conformance battery drives ------

    def advance(
        self, session: Any, *, steps: int | None = None, start_step: int = 0
    ) -> SimRunResult:
        return self.run(session, steps=steps, start_step=start_step)

    def step_once(self, session: Any, step: int, phase: str | None) -> Any:
        """One control point plus its application, with no loop around it."""
        frame = self.build_frame(session, step, phase)
        outcome = session.control_point(frame)
        self.apply_outcome(session, outcome)
        return outcome

    def apply_outcome(self, session: Any, outcome: Any) -> bool:
        """Apply one outcome's verbs and advance the plant. Public, so the
        conformance battery (``tests/contract/test_conformance.py``) drives the host
        through it instead of calling ``_apply`` with a hand-rolled
        ``type("R", (), {...})()`` stub."""
        self.step = int(outcome.step)
        return self._apply(session, outcome, SimRunResult(steps=0, status="partial"))

    def knob_value(self, name: str) -> float:
        return float(self._knob_values.get(name, 0.0))

    def counters_per_step(self) -> Mapping[str, float]:
        return {
            "samples": float(self.samples_per_step),
            "tokens": float(self.tokens_per_step),
            "wall_s": float(self.seconds_per_step),
        }

    # -- plant state -------------------------------------------------------

    def snapshot(self) -> PlantState:
        return PlantState(
            y=self.plant.y,
            t=self.plant.t,
            step=self.step,
            knobs=dict(self._knob_values),
            best_quality=self.best_quality,
            rng_state=_rng_to_json(self.plant._rng.getstate()),
        )

    def restore(self, state: PlantState) -> None:
        self.plant.y = state.y
        self.plant.t = state.t
        self.step = state.step
        self._knob_values.update(state.knobs)
        self.best_quality = state.best_quality
        if state.rng_state is not None:
            # The plant's noise stream is plant state. Composer serializes RNG into
            # the same artifact for exactly this reason (checkpoint.py:1101): a
            # resume that re-seeds is not the same run.
            self.plant._rng.setstate(_rng_from_json(state.rng_state))

    def save_plant_checkpoint(self, tag: str, step: int) -> str:
        """Snapshot the plant. ``step`` must be the step the plant is actually at.

        A caller can get this wrong: an auto-checkpoint taken *after* ``_apply`` has
        performed a rollback in the same iteration, using the loop-local step while
        ``self.step`` has been rewound, would mint ``auto-000900`` whose
        ``plant.json`` says step 800 against a manifest saying 900. A later rollback
        would then restore step-800 state while ``AFTER_ROLLBACK`` is stamped 900,
        so the receipt would name a resume point the run did not resume at.
        Refusing the inconsistent pair at its source is cheaper than detecting it
        later.
        """
        if int(step) != int(self.step):
            raise ValueError(
                f"save_plant_checkpoint(step={step}) but the plant is at step "
                f"{self.step}; the manifest and the plant file would disagree and a "
                f"rollback would restore one while reporting the other"
            )
        ckpt_id = f"{tag}-{step:06d}"
        self._plant_states[ckpt_id] = self.snapshot()
        if self.store is not None:
            path = self.store.dir_for(ckpt_id)
            path.mkdir(parents=True, exist_ok=True)
            (path / "plant.json").write_text(
                json.dumps(self._plant_states[ckpt_id].as_dict(), sort_keys=True)
            )
        return ckpt_id

    def restore_plant_checkpoint(self, ckpt_id: str) -> None:
        if ckpt_id in ("latest_good", "latest") and self._latest_good:
            ckpt_id = self._latest_good
        state = self._plant_states.get(ckpt_id)
        if state is None and self.store is not None:
            # A resumed *process* has an empty in-memory registry — the realistic
            # path, and the one the round-trip test must exercise.
            path = self.store.dir_for(ckpt_id) / "plant.json"
            if path.exists():
                state = PlantState.from_dict(json.loads(path.read_text()))
                self._plant_states[ckpt_id] = state
        if state is None:
            raise KeyError(
                f"no plant checkpoint {ckpt_id!r}; have {sorted(self._plant_states)}"
            )
        self.restore(state)

    def resolve_ckpt(self, name: str) -> str:
        if name in ("latest_good", "latest"):
            if not self._latest_good:
                raise KeyError("no checkpoint has been saved yet; nothing to roll back to")
            return self._latest_good
        return name

    # -- signals -----------------------------------------------------------

    def observe(self, step: int) -> dict[str, float]:
        values = {name: fn(self, step) for name, fn in self.signal_fns.items()}
        return self.faults.corrupt(step, values)

    def counters(self, step: int) -> dict[str, float]:
        return {
            "samples": float(step * self.samples_per_step),
            "tokens": float(step * self.tokens_per_step),
            "wall_s": float(step * self.seconds_per_step),
        }

    def build_frame(self, session: Any, step: int, phase: str | None) -> SignalFrame:
        return session.signals.build_frame(
            run_id=session.run_id,
            branch_id=session.audit.branch_id,
            step=step,
            host_signals=self.observe(step),
            knobs=dict(self._knob_values),
            counters=self.counters(step),
            phase=phase,
            pull_context=self,
        )

    # -- the loop ----------------------------------------------------------

    def run(
        self,
        session: Any,
        *,
        steps: int | None = None,
        on_step: Callable[[int, ControlOutcome], None] | None = None,
        start_step: int = 0,
        until_step: int | None = None,
        replay_budget: float = 4.0,
    ) -> SimRunResult:
        """"Train" under the contract, for the number of steps **the contract owns**.

        ``steps`` is reconciled against ``session.budget`` and a disagreement is a
        hard refusal (:func:`~actuator.contract.host.reconcile_steps`). Omit it and
        the budget decides, which is the shape that cannot disagree at all. The
        StepBudget is a single frozen accounting owned by the contract because
        separate derivations of one step count can disagree: under the reference
        recipe's phases, a host that ran 40 steps against a 400-step budget would
        never leave the first phase, so every phase-scoped ownership window in the
        recipe would be wrong.

        ``replay_budget`` bounds total control points at ``steps * replay_budget``.
        A rollback genuinely rewinds the step counter — that is what a rollback *is*
        — so a guardrail that trips on a condition the rollback does not clear will
        loop forever. Real hosts bound this with ``max_duration``; an unbounded loop
        here would be the host hiding a control failure rather than surfacing it, so
        exhausting the budget is a terminal status the receipt shows.
        """
        budget = getattr(session, "budget", None)
        steps = reconcile_steps(
            budget, steps=steps, start_step=start_step, until_step=until_step
        )
        self.bind(session)
        result = SimRunResult(steps=0, status="completed")
        manifest: dict[str, Any] = {"host": self.host_id}
        if start_step + steps != int(budget.total_optimizer_steps):
            # A declared prefix of the budget. Recorded, because "this run covered
            # 0-120 of a 400-step schedule" is exactly the fact a reader of the audit
            # needs in order not to misread the phases.
            manifest["partial_run"] = {
                "start_step": start_step,
                "until_step": start_step + steps,
                "total_optimizer_steps": int(budget.total_optimizer_steps),
            }
        session.run_start(step=start_step, manifest=manifest)

        self.step = start_step
        end = start_step + steps
        max_control_points = max(1, int(steps * replay_budget))
        control_points = 0
        while self.step < end:
            if control_points >= max_control_points:
                result.status = "replay_budget_exhausted"
                session.audit.note(
                    "run.replay_budget_exhausted",
                    {
                        "control_points": control_points,
                        "budget": max_control_points,
                        "rollbacks": len(result.rollbacks),
                    },
                    step=self.step,
                )
                break
            control_points += 1
            step = self.step
            phase = (
                session.phases.step(step) if getattr(session, "phases", None) else None
            )

            # PRE_STEP: grads exist, a same-step skip is still possible.
            session.bus.publish(
                EventType.PRE_STEP, step=step, payload={"phase": phase}
            )
            observed = self.observe(step)
            session.bus.publish(
                EventType.LOSS_READY,
                step=step,
                payload={k: v for k, v in observed.items() if k.startswith("loss")}
                or {"observed": len(observed)},
            )

            self._deliver_pending_evals(session, step)

            frame = self.build_frame(session, step, phase)
            outcome = session.control_point(frame)
            result.verbs.extend(v.kind for v in outcome.verbs)

            halted = self._apply(session, outcome, result)
            if on_step is not None:
                on_step(step, outcome)
            result.trace.append(
                {
                    "step": step,
                    "phase": phase,
                    "y": self.plant.y,
                    "knobs": dict(self._knob_values),
                    "verbs": [v.kind for v in outcome.verbs],
                }
            )
            result.steps += 1

            if halted:
                result.status = "halted"
                result.halted_at = step
                break

            if (
                self.auto_checkpoint_every
                and not self._rolled_back
                and self.step % self.auto_checkpoint_every == 0
                and self.store is not None
            ):
                # `self.step`, never the loop-local one: a rollback earlier in this
                # same iteration rewinds the plant, and checkpointing the rewound
                # plant under the pre-rollback step would make the pair inconsistent.
                self._do_checkpoint(session, "auto", result)

            self.step += 1

        # A run must not end quiesced: AFTER_PAUSE declares it pairs with
        # AFTER_RESUME, and `ordering_violations` rule 7 enforces that.
        self._maybe_resume(session, self.step, forced=True)
        session.run_end(step=self.step, status=result.status)
        return result

    # -- verb application --------------------------------------------------

    def _apply(self, session: Any, outcome: ControlOutcome, result: SimRunResult) -> bool:
        """Apply the staged verbs, then advance the plant. Apply-before-advance."""
        step = outcome.step
        self.applied_verbs.extend(outcome.verbs)
        halt = False
        skip_step = False
        skip_batch = False
        rolled_back = False

        self._maybe_resume(session, step)

        for v in outcome.verbs:
            if v.kind == VerbKind.SKIP_STEP:
                skip_step = True
                session.confirm_verb(v, applied_at_step=step, payload={"skipped": True})
            elif v.kind == VerbKind.SKIP_BATCH:
                # Same tick, and the confirmation says so. This host consumes the
                # flag later in this call, before the plant advances, so
                # ``applied_at_step=step + 1`` would be a false receipt for a
                # same-step effect.
                skip_batch = True
                session.confirm_verb(v, applied_at_step=step, payload={"discarded": True})
            elif v.kind == VerbKind.PAUSE_SUBPROCESS:
                watchdog = int(v.param_dict.get("watchdog_s", 0) or 0)
                self._paused_until = step + max(1, watchdog)
                session.confirm_verb(
                    v, applied_at_step=step, payload={"until_step": self._paused_until}
                )
            elif v.kind == VerbKind.HALT:
                halt = True
                session.confirm_verb(v, applied_at_step=step)
            elif v.kind == VerbKind.REQUEST_EVAL:
                probe = str(v.param_dict.get("probe", "probe/eval"))
                self._pending_evals.append((step + self.eval_latency_steps, probe))
                session.confirm_verb(v, applied_at_step=step, confirmed="inferred")
            elif v.kind == VerbKind.SAVE_CHECKPOINT:
                ckpt_id = self._do_checkpoint(
                    session, str(v.param_dict.get("tag", "tag")), result
                )
                session.confirm_verb(v, applied_at_step=step, payload={"ckpt_id": ckpt_id})
            elif v.kind == VerbKind.ROLLBACK:
                rolled_back = self._do_rollback(session, v, result)

        # Advance the plant unless the step was skipped, the batch was discarded, or
        # the loop is quiesced. A paused loop keeps draining control — that is the
        # whole point of Interactive Training 2's gate-with-drain — it just does not
        # train.
        u = float(self._knob_values.get(self.knob_name, 0.0))
        if skip_batch:
            u = 0.0
        if (
            not skip_step
            and not rolled_back  # a rollback rewinds the plant; advancing it in the
            # same tick would put the resumed run one step ahead of the state that
            # was checkpointed, so the restored trajectory is not reproducible
            and not self.paused(step)
            and not self.faults.stalled(step)
        ):
            self.plant.b0_nominal = self._drifted_b0(step)
            self.plant.step(u)
        self._rolled_back = rolled_back
        return halt

    def paused(self, step: int) -> bool:
        return self._paused_until is not None and step < self._paused_until

    def _maybe_resume(self, session: Any, step: int, *, forced: bool = False) -> None:
        """Publish ``AFTER_RESUME`` when the watchdog expires.

        ``AFTER_PAUSE`` is declared to pair with ``AFTER_RESUME`` (``events.py``),
        and this is what publishes the second half. Without it the pairing would be
        structurally unsatisfiable, and the plant would resume advancing after a
        confirmed ``pause_subprocess`` with no event saying so — a false account in
        the audit stream, which is the one thing the after-event discipline exists
        to prevent.
        """
        if self._paused_until is None or (step < self._paused_until and not forced):
            return
        until, self._paused_until = self._paused_until, None
        session.bus.publish(
            EventType.AFTER_RESUME,
            step=step,
            payload={
                "ok": True,
                "confirmed": "host",
                "paused_until_step": until,
                "reason": "run ended while quiesced" if forced else "pause watchdog expired",
            },
        )

    def _drifted_b0(self, step: int) -> float:
        base = getattr(self, "_b0_base", None)
        if base is None:
            base = self.plant.b0_nominal
            self._b0_base = base
        return base * self.faults.gain_multiplier(step)

    def _do_checkpoint(self, session: Any, tag: str, result: SimRunResult) -> str:
        """Mint a pair at the step the plant is *actually* at. One derivation only."""
        step = self.step
        ckpt_id = self.save_plant_checkpoint(tag, step)
        if self.store is not None:
            self.store.save(session, ckpt_id=ckpt_id, step=step, plant_ref="plant.json")
        self._latest_good = ckpt_id
        result.checkpoints.append(ckpt_id)
        session.bus.publish(
            EventType.CKPT_SAVED,
            step=step,
            payload={"ckpt_id": ckpt_id, "step": step, "controller_state_ref": "paired"},
        )
        return ckpt_id

    def plant_step_of(self, ckpt_id: str) -> int | None:
        """The step recorded in a checkpoint's ``plant.json``, for the pairing check.

        **The file wins over the in-memory cache.** The manifest-vs-plant check
        exists to compare two records of one fact, and the file is the one
        ``restore_plant_checkpoint`` will actually read on a resumed process.
        Preferring the cache would make the strongest form of the check reachable
        only on the cold path — which is not the in-run rollback path, i.e. not the
        path a guardrail takes.
        """
        if self.store is not None:
            path = self.store.dir_for(ckpt_id) / "plant.json"
            if path.exists():
                return int(json.loads(path.read_text())["step"])
        state = self._plant_states.get(ckpt_id)
        return None if state is None else int(state.step)

    def _do_rollback(self, session: Any, v: Verb, result: SimRunResult) -> bool:
        if self.store is None:
            logger.warning("rollback requested but this host has no checkpoint store")
            session.confirm_verb(v, ok=False, error="no checkpoint store")
            return False
        try:
            ckpt_id = self.resolve_ckpt(str(v.param_dict.get("ckpt", "latest_good")))
        except KeyError as exc:
            session.confirm_verb(v, ok=False, error=str(exc))
            return False
        from_step = self.step
        try:
            payload = rollback(
                session,
                self.store,
                ckpt_id=ckpt_id,
                restore_plant=self.restore_plant_checkpoint,
                fork=bool(v.param_dict.get("fork", True)),
                reason=str(v.param_dict.get("reason", "rollback")),
                from_step=from_step,
                # The manifest's step and the plant file's step are two records of
                # one fact; the rollback path compares them.
                plant_step=self.plant_step_of(ckpt_id),
            )
        except (CheckpointPairError, RequiredControllerMissing, ValueError) as exc:
            # A refused rollback is an audited non-application. Letting it propagate
            # would leave the verb's outcome unpatched.
            session.confirm_verb(v, ok=False, error=str(exc))
            session.audit.note(
                "rollback.refused",
                {"ckpt_id": ckpt_id, "from_step": from_step, "error": str(exc)},
                step=from_step,
            )
            return False
        result.rollbacks.append(payload)
        session.confirm_verb(v, applied_at_step=self.step, payload=payload)
        return True

    def _deliver_pending_evals(self, session: Any, step: int) -> None:
        due = [(at, probe) for at, probe in self._pending_evals if at <= step]
        for at, probe in due:
            self._pending_evals.remove((at, probe))
            requested_at = at - self.eval_latency_steps
            # Evaluated *at the step it is stamped with*: computed at the current
            # step and stamped with the request step, it would carry metadata that
            # does not describe the value, in a contract that makes staleness
            # first-class.
            value = (
                self.signal_fns[probe](self, requested_at)
                if probe in self.signal_fns
                else 0.0
            )
            session.report_signal(
                probe, value, requested_at, counters=self.counters(requested_at)
            )

    # -- convenience signal builders --------------------------------------

    @staticmethod
    def pv(host: SimulatedPlantHost, step: int) -> float:
        return host.plant.y

    @staticmethod
    def quality_cliff(at_step: int, before: float = 0.05, after: float = 1.4) -> Callable:
        """A scripted capability cliff — the probe-cliff guardrail's PV.

        Note the polarity: ``BestSeenDelta`` is a **badness** predicate — it tracks
        the running minimum and breaches when the value climbs above
        ``best + delta``. So this signal is capability *loss*, where lower is better.
        """

        def fn(host: SimulatedPlantHost, step: int) -> float:
            return before if step < at_step else after

        return fn

    @staticmethod
    def knob_readback(name: str) -> Callable:
        def fn(host: SimulatedPlantHost, step: int) -> float:
            return float(host._knob_values.get(name, 0.0))

        return fn

    @staticmethod
    def grad_norm(scale: float = 1.0, spike_at: int | None = None) -> Callable:
        def fn(host: SimulatedPlantHost, step: int) -> float:
            base = scale * (1.0 + 0.1 * math.sin(step / 7.0))
            if spike_at is not None and step >= spike_at:
                return base * 20.0
            return base

        return fn
