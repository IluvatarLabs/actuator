"""One call that puts a stock TRL run under contract — the zero-code-change tier.

Everything here is assembly, not mechanism: :class:`~actuator.adapters.trl.host.TRLHost`
declares the capabilities, :class:`~actuator.adapters.trl.callback.ActuatorCallback`
is the control point, and :func:`actuator.contract.build` preflights the recipe.
:func:`attach` says all of that in one line, and that line is the difference
between a demo and an adoption path::

    run = attach(trainer, RECIPE, audit_path="run.jsonl")
    run.train()
    print(format_receipt(run))

Four things :func:`attach` does that are easy to get wrong by hand:

1. **The gradient-domain sensors are wired to the only event that can read them.**
   ``on_step_end`` — where the frame is built — runs after ``zero_grad()``. A
   sensor registered as an innocent-looking ``lambda`` on the frame would find no
   gradients and report whatever a missing reading turns into. The sensors run at
   ``on_pre_optimizer_step`` and their readings are carried forward.
2. **A grad-norm sensor behind transformers' fixed clip is refused**, not run.
   See :class:`~actuator.adapters.trl.host.GradClip` for why.
3. **The callback is of a class made for this run**
   (:func:`~actuator.adapters.trl.callback.callback_for`), because on resume
   transformers *reconstructs* it from its class and JSON args alone
   (``trainer.py:3756``).
4. **Prevention is armed from the assembled bindings**, not from the recipe text:
   :class:`~actuator.adapters.trl.host.GradientInterlock` engages only when a
   binding that survived preflight at ``guard`` or ``active`` observes a
   gradient-domain non-finite signal. A shadowed run keeps its counterfactual.

The receipt is the product's promise in one screen: what was declared, what fired,
what was suppressed, and whether the audit is internally consistent. It is
assembled from the audit log, never from the run's own optimism — the status comes
from a verb Actuator emitted, not from ``control.should_training_stop``, which
transformers' own ``DefaultFlowCallback`` also raises at ``max_steps``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

Self = TypeVar("Self", bound="AttachedRun")

from actuator.adapters.trl.callback import _LIVE_RUNS, callback_for, register_run, unregister_run
from actuator.adapters.trl.host import DECISION_RANK, TRLHost, TRLRunResult
from actuator.contract import (
    Assembly,
    SignalSpec,
    SuppressionCause,
    build,
    ordering_violations,
    tree_violations,
)

logger = logging.getLogger(__name__)

__all__ = ["AttachedRun", "attach", "format_receipt"]


GRAD_SENSOR_KINDS: dict[str, str] = {
    "stability/non_finite": "non_finite",
    "stability/grad_zscore": "grad_zscore",
    "stability/grad_norm": "grad_norm",
}
"""Signal name -> gradient-domain sensor kind, for the names the presets use.

Deliberately a closed table. A signal this module does not recognise is left for
the caller to supply through ``signals=``: guessing that ``probe/anything`` should
be fed from the gradient domain would be exactly the kind of silent mis-wiring the
contract exists to make impossible.
"""


@dataclass
class AttachedRun:
    """A trainer, a preflighted control system, and the wire between them.

    Usable as a context manager, and worth being one: :attr:`run_key` holds a
    strong reference to the host, which holds the trainer, which holds the model.
    ``train()`` deliberately does *not* unregister — a resumed run has to find its
    session — so an exception on the happy path would otherwise leak the whole model
    for the process lifetime, which in a sweep or a notebook is gigabytes per run.
    """

    host: TRLHost
    assembly: Assembly
    trainer: Any
    run_key: str
    audit_path: Path | None = None
    result: TRLRunResult | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def qualifications(self) -> Mapping[str, Any]:
        """``signal -> Qualification`` as **preflight recomputed** it.

        Not stored: a second copy could drift from the report, and the report is
        what refused the run if it had to. Rendered in the receipt, so a run
        records the gate it passed rather than the flag it declared.
        """
        report = self.assembly.report
        return dict(getattr(report, "qualifications", {}) or {})

    @property
    def session(self) -> Any:
        return self.assembly.session

    def train(self, *, steps: int | None = None, start_step: int = 0) -> TRLRunResult:
        """Run ``trainer.train()`` under the contract. Returns the run result."""
        self.result = self.host.advance(self.session, steps=steps, start_step=start_step)
        self.session.audit.close()
        return self.result

    def close(self) -> None:
        unregister_run(self.run_key)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- receipt -----------------------------------------------------------

    def receipt(self) -> dict[str, Any]:
        """The run, as the audit log describes it. Never as the run describes itself."""
        session = self.session
        records = session.audit.records()

        applied: dict[str, list[tuple[int, float]]] = {}
        shadowed: dict[str, int] = {}
        suppression: dict[str, int] = {}
        for r in records:
            for w in r.writes:
                if w.suppressed_by is None:
                    applied.setdefault(w.controller, []).append((r.step_decided, w.applied))
                else:
                    shadowed[w.controller] = shadowed.get(w.controller, 0) + 1
                    suppression[w.suppressed_by] = suppression.get(w.suppressed_by, 0) + 1
            if r.suppressed_by:
                suppression[r.suppressed_by] = suppression.get(r.suppressed_by, 0) + 1

        verbs: dict[str, int] = {}
        verbs_applied: dict[str, int] = {}
        breaches: list[dict[str, Any]] = []
        for r in records:
            for verb_index, v in enumerate(r.verbs):
                confirmation = r.outcome_for_verb(verb_index)
                honoured = confirmation.get("ok") is True
                suppressed_by = None if honoured else r.suppressed_by or (
                    "host confirmation failed"
                    if confirmation.get("ok") is False
                    else "confirmation missing"
                )
                verbs[v.kind] = verbs.get(v.kind, 0) + 1
                if honoured:
                    verbs_applied[v.kind] = verbs_applied.get(v.kind, 0) + 1
                breaches.append(
                    {
                        "step": r.step_decided,
                        "controller": r.controller_id,
                        "verb": v.kind,
                        "mode": r.mode,
                        "cause": r.cause,
                        # A shadowed verb is a *counterfactual*: recorded in full so
                        # the ladder can be audited, never applied to the plant.
                        "honoured": honoured,
                        "suppressed_by": suppressed_by,
                        "outcome": confirmation,
                        "inputs": {i.name: i.value for i in r.inputs},
                    }
                )

        result = self.result
        return {
            "run_id": session.run_id,
            "host": self.host.host_id,
            "transport": session.capabilities.transport,
            "world_size": session.capabilities.world_size,
            "decision_rank": session.decision_rank,
            "steps": result.steps if result else 0,
            "budget": self.assembly.budget.total_optimizer_steps,
            "status": result.status if result else "not started",
            "halted_at": result.halted_at if result else None,
            "preflight": self.assembly.report.verdict if self.assembly.report else "n/a",
            "capped": dict(getattr(session.report, "capped", {}) or {}),
            "controllers": [
                {
                    "id": b.controller_id,
                    "kind": b.kind,
                    "mode": b.mode,
                    "setpoint": _setpoint_of(self.assembly, b.controller_id),
                    "verbs": sorted(b.verbs),
                }
                for b in self.assembly.bindings
            ],
            "knobs": {
                name: self.host.knob_value(name) for name in self.assembly.knobs.names
            },
            "verbs": verbs,
            "verbs_applied": verbs_applied,
            "breaches": breaches,
            "signal_readings": {
                name: sum(1 for r in records for i in r.inputs if i.name == name)
                for name in self.assembly.signals.names
            },
            "applied_writes": {k: len(v) for k, v in applied.items()},
            "shadow_writes": shadowed,
            "suppressions": suppression,
            "grad_clip": self.host.grad_clip.as_dict(),
            "interlock": self.host.interlock.as_dict(),
            "restart_from": getattr(self.host, "restart_from", None),
            "batch_restarts": list(result.batch_restarts) if result else [],
            "seams": self.host.seam_report.as_dict(),
            "qualified_signals": {
                name: q.as_dict() for name, q in self.qualifications.items()
            },
            "anchor": (
                anchor.as_dict() if (anchor := getattr(self.trainer, "actuator_anchor", None)) else None
            ),
            "distill": (
                tier.as_dict()
                if (tier := getattr(self.trainer, "actuator_distill", None))
                else None
            ),
            "sensor_diagnostics": {
                name: {
                    k: v
                    for k, v in meta.items()
                    if k in ("armed", "in_warmup", "degenerate_variance", "non_finite", "fired")
                }
                for name, meta in self.host.sensor_meta.items()
            },
            "decision_records": len(records),
            "audit_rows": len(session.audit.rows()),
            "ordering_violations": ordering_violations(session.bus),
            "tree_violations": tree_violations(records, session.audit.tree),
            "audit_path": str(self.audit_path) if self.audit_path else None,
            "notes": list(self.notes),
        }


def _setpoint_of(assembly: Assembly, controller_id: str) -> Any:
    cfg = dict(assembly.config.get("controllers", {})).get(controller_id, {})
    setpoint = cfg.get("setpoint")
    if isinstance(setpoint, Mapping):
        return setpoint.get("value", dict(setpoint))
    predicate = cfg.get("predicate")
    if isinstance(predicate, Mapping):
        return f"{predicate.get('kind')}({predicate.get('threshold', predicate.get('delta'))})"
    return None


def attach(
    trainer: Any,
    recipe: Mapping[str, Any],
    *,
    signals: Mapping[str, Callable[[Any, int], float]] | None = None,
    schedules: Mapping[str, Callable[[int], float]] | None = None,
    grad_tracker: Any = None,
    audit_path: str | Path | None = None,
    host_id: str = "trl",
    supervisor: bool = False,
    grad_clip: str = "trainer",
    run_key: str | None = None,
) -> AttachedRun:
    """Put ``trainer`` under ``recipe``. One construct; everything else is derived.

    Args:
        trainer: any constructed ``Trainer``/``SFTTrainer``/``DPOTrainer``. It is
            mutated only in the one way the adapter documents as forced
            (``restore_callback_states_from_checkpoint``) plus the clip hand-over when
            ``grad_clip="actuator"``; Liger stays as built, and ``loss.beta`` writes
            reach its loss (TRL 1.14 reads ``trainer.beta`` on the Liger path too).
        recipe: the AHC recipe. Its ``signals``/``knobs``/``controllers`` are the
            declaration; nothing here adds to it.
        signals: extra ``name -> fn(host, step)`` readings for signals this module
            does not know how to wire. Takes precedence over the built-in table.
        schedules: ``name -> fn(step)`` for every ``kind: feedforward`` controller
            the recipe declares. Passed straight through to
            :func:`actuator.contract.build`; nothing here interprets one, for the
            same reason nothing here invents a signal reading. A recipe declaring
            a feedforward controller whose schedule is not supplied is refused at
            assembly, before the run starts.
        grad_tracker: a pre-configured
            :class:`~actuator.sensors.stability.GradNormTracker` for
            ``stability/grad_zscore`` (warm-up length, z threshold). Default
            settings otherwise.
        grad_clip: ``"trainer"`` or ``"actuator"`` — see
            :class:`~actuator.adapters.trl.host.GradClip`.
        audit_path: append-only JSONL destination. When omitted, a recipe-level
            ``audit.path`` is honoured; otherwise the log defaults to
            ``<trainer.args.output_dir>/actuator-audit.jsonl`` so an attached
            training run cannot silently become evidence-free.
        run_key: the name this run is registered under, unique among the runs live in
            this process. A checkpoint resumes whatever key it carries.

    Raises:
        ValueError: if the recipe senses a gradient-norm magnitude while
            transformers still holds a fixed clip in front of the sensor, or if a live
            run is attached to ``trainer`` (a checkpoint holds one run's control state).
    """
    if any(getattr(host, "trainer", None) is trainer for _session, host in _LIVE_RUNS.values()):
        raise ValueError("a live run is attached to this trainer: build a new trainer for this run")
    declared = dict(recipe.get("signals", {}))
    signal_fns, specs, sensors, notes = _wire_signals(declared, signals, grad_tracker)

    host = TRLHost(
        host_id=host_id,
        supervisor=supervisor,
        grad_clip=grad_clip,
        signal_specs=tuple(specs),
        signals=signal_fns,
    )
    host.grad_sensors = sensors
    host.attach(trainer)
    host.refuse_blind_grad_sensing()

    configured_audit = dict(recipe.get("audit", {})).get("path")
    path: Path | None
    if host.rank != DECISION_RANK:
        # One writer: the decision rank keeps the audit log. This rank's session holds its
        # rows in memory, writes no run-state journal, and never decides.
        path = None
        audit = {k: v for k, v in dict(recipe.get("audit", {})).items() if k != "path"}
        recipe = {**recipe, "audit": audit}
    elif audit_path is not None:
        path = Path(audit_path)
    elif configured_audit:
        path = Path(configured_audit)
    else:
        output_dir = getattr(getattr(trainer, "args", None), "output_dir", None)
        if not output_dir:
            raise ValueError(
                "attach() requires audit_path= or trainer.args.output_dir; "
                "a training run without a persistent audit destination is refused"
            )
        path = Path(output_dir) / "actuator-audit.jsonl"
    assembly = build(recipe, host=host, audit_path=path, schedules=schedules)
    # The session takes its rank and its decision transport from the host (the
    # contract's injectable `broadcast`, identity on one process).
    assembly.session.rank = host.rank
    assembly.session.broadcast = host.broadcast
    if path is None:
        assembly.session.run_journal = None
    _arm_interlock(host, assembly, sensors)

    key = run_key or f"{assembly.session.run_id}-{id(host):x}"
    register_run(key, assembly.session, host)
    trainer.add_callback(callback_for(host)(key))

    return AttachedRun(
        host=host,
        assembly=assembly,
        trainer=trainer,
        run_key=key,
        audit_path=path,
        notes=notes,
    )


def _arm_interlock(host: TRLHost, assembly: Assembly, sensors: Mapping[str, Any]) -> None:
    """Point prevention at the gradient-domain signals this run actually wired.

    Arming itself is re-derived from the **assembled** bindings — after preflight,
    after any preflight cap — because a recipe's declared mode is a request and the
    binding is the verdict. A controller capped down to ``guard`` still protects;
    one left at ``shadow`` deliberately does not, and that is the whole content of
    the two demo variants.
    """
    host.interlock.watch = frozenset(
        name for name, (kind, _sensor) in dict(sensors).items() if kind == "non_finite"
    )
    host.interlock.refresh(assembly.bindings)


def _wire_signals(
    declared: Mapping[str, Mapping[str, Any]],
    overrides: Mapping[str, Callable[[Any, int], float]] | None,
    grad_tracker: Any,
) -> tuple[dict[str, Any], list[SignalSpec], dict[str, tuple[str, Any]], list[str]]:
    """Build the host's read surface from the recipe's declaration.

    Only ``mode: host`` signals are wired here: ``push`` arrives from an eval
    worker and ``pull`` is a closure the recipe already carries, and quietly
    supplying a host reading for either would give a signal two sources.
    """
    overrides = dict(overrides or {})
    signal_fns: dict[str, Any] = {}
    specs: list[SignalSpec] = []
    sensors: dict[str, tuple[str, Any]] = {}
    notes: list[str] = []

    for name, cfg in declared.items():
        mode = cfg.get("mode", "host")
        if mode != "host":
            continue
        specs.append(
            SignalSpec(
                name=name,
                mode="host",
                reduce=cfg.get("reduce", "mean"),
                unit=cfg.get("unit", ""),
                qualified=bool(cfg.get("qualified", False)),
            )
        )
        if name in overrides:
            signal_fns[name] = overrides[name]
            continue
        kind = GRAD_SENSOR_KINDS.get(name)
        if kind is None:
            raise ValueError(
                f"recipe declares host signal {name!r} but nothing supplies it. Pass "
                f"signals={{{name!r}: fn}} to attach(). A declared-but-unsupplied "
                f"signal would reach controllers as an absent input, which the audit "
                f"records honestly but which is almost never what the author meant."
            )
        sensors[name] = (kind, _make_sensor(kind, name, grad_tracker))
        signal_fns[name] = _reading(name)
        notes.append(f"{name} <- gradient domain at on_pre_optimizer_step ({kind})")

    for name in overrides:
        if name not in signal_fns:
            raise ValueError(
                f"signals= supplies {name!r}, which the recipe does not declare. Two "
                f"places to state one fact is how a run ends up steering on a number "
                f"nobody declared."
            )
    return signal_fns, specs, sensors, notes


def _make_sensor(kind: str, name: str, grad_tracker: Any) -> Any:
    from actuator.sensors.stability import GradNormSensor, GradNormTracker, NonFiniteSensor

    if kind == "non_finite":
        return NonFiniteSensor(name=name, reduce="max")
    if kind == "grad_zscore":
        return GradNormSensor(tracker=grad_tracker or GradNormTracker(), name=name, reduce="max")
    return None  # "grad_norm" is the raw probe; there is no sensor object to make


def _reading(name: str) -> Callable[[Any, int], float]:
    """Read what the sensor recorded at ``on_pre_optimizer_step`` this step.

    ``nan`` — never ``0.0`` — before the first reading exists. Zero is a
    *plausible* gradient norm and a *clean* NaN verdict, so substituting it would
    make "not measured yet" indistinguishable from "measured, and healthy".
    """

    def fn(host: Any, step: int) -> float:
        return float(host.sensor_values.get(name, float("nan")))

    return fn


# ---------------------------------------------------------------------------
# Receipt
# ---------------------------------------------------------------------------


def _row(label: str, value: object) -> str:
    return f"  {label:<30} {value}"


_HELD_BY = {
    SuppressionCause.COOLDOWN: "its cooldown",
    SuppressionCause.PATIENCE: "its patience (the condition had not held long enough)",
    SuppressionCause.DEADBAND: "the knob's deadband (a change too small to apply)",
    SuppressionCause.STALE_INPUT: "a stale input",
    SuppressionCause.SHADOW: "shadow mode (it records, never acts)",
    SuppressionCause.OFF: "mode off",
    SuppressionCause.NOT_OWNER: "a knob or action this controller may not write",
    SuppressionCause.GUARD_MODE: "guard mode (it may stop the run, never change a knob)",
    SuppressionCause.EXPIRED: "expiry (it reached the step boundary too late)",
}
"""Why a decision was held back (``SuppressionCause``, ``actuator.contract.events``), in the
record's words; a reason not listed (a host's own, such as a failed confirmation) prints as it
was recorded."""


def _listed(values: Mapping[str, Any] | list[Any] | None) -> str:
    """A count or value per name as the record prints it, ``name value`` pairs joined by commas
    (a list, its items), or ``none``: the reader gets words, not a Python mapping."""
    if not values:
        return "none"
    if isinstance(values, list):
        return ", ".join(str(item) for item in values)
    return ", ".join(f"{name} {value}" for name, value in values.items())


def _held(counts: Mapping[str, int] | None) -> str:
    """The decisions held back, each count with its reason in words (:data:`_HELD_BY`)."""
    if not counts:
        return "none"
    return ", ".join(f"{count} by {_HELD_BY.get(cause, cause)}" for cause, count in counts.items())


def _interlock_rows(interlock: Mapping[str, Any]) -> list[str]:
    """The line that says whether the breaching update reached the weights.

    Without it a receipt can print ``verbs applied to the plant {'halt': 1}`` and
    ``halted at step 25`` over a model whose every parameter tensor is NaN — every
    statement true, and the impression they combine to give false. A guardrail's
    receipt has to distinguish *stopped the run* from *saved the weights*, because
    those are the two different things a reader is buying.
    """
    applied = interlock["breaching_update_applied"]
    if applied is None and not interlock["armed"]:
        return []
    rows = [
        _row(
            "non-finite update guard",
            f"{'watching' if interlock['armed'] else 'not watching'}"
            + (f" {interlock['signal']}" if interlock["signal"] else "")
            + f": {interlock['breaches']} step(s) with non-finite gradients, "
            f"{interlock['prevented']} kept from the weights",
        )
    ]
    if applied is None:
        rows.append(
            _row("  breaching update", "n/a - no non-finite gradient was observed")
        )
    elif applied:
        rows.append(
            _row(
                "  breaching update",
                "APPLIED to the weights (halt takes effect at the next step "
                "boundary; the step that breached had already reached the optimizer)",
            )
        )
    else:
        rows.append(
            _row(
                "  breaching update",
                f"NOT applied - {interlock['tensors_zeroed']} gradient tensor(s) "
                f"zeroed before optimizer.step()",
            )
        )
    return rows


def format_receipt(run: AttachedRun, *, width: int = 74) -> str:
    """The receipt, as plain text. What was declared, what fired, what was hidden.

    Headed by what ran: the trainer's class, and the engine it trained on where Actuator built
    it (``appliance.build_trainer`` stamps ``actuator_engine``). Its first lines say what the
    file is, the control component's own record, and, for a run Actuator built and recorded in a
    run folder (the folder its audit log is written in), the command that gives the plain account
    of the whole run (``actuator explain RUN --plain``)."""
    r = run.receipt()
    engine = getattr(run.trainer, "actuator_engine", None)
    trained = type(run.trainer).__name__ + (f", {engine} engine" if engine else "")
    out: list[str] = ["", "=" * width, f"  Actuator — control record ({trained})", "=" * width]
    out.append("  The control component's own record of this run.")
    if engine is not None and run.audit_path is not None:
        out.append(f"  The plain account of the run: actuator explain {run.audit_path.parent} --plain")
    out.append(_row("run / trained by", f"{r['run_id']}  on  {trained} ({r['transport']})"))
    out.append(_row("steps run / budget", f"{r['steps']} / {r['budget']}"))
    out.append(_row("terminal status", r["status"]))
    if r["halted_at"] is not None:
        out.append(_row("  halted at step", r["halted_at"]))
    out.append(_row("preflight", r["preflight"]))
    if r["capped"]:
        out.append(_row("  capped by preflight", _listed(r["capped"])))
    out.append("")

    out.append("  SETPOINTS AND GUARDRAILS")
    for c in r["controllers"]:
        target = "" if c["setpoint"] is None else f"  target={c['setpoint']}"
        verbs = f"  actions: {_listed(c['verbs'])}" if c["verbs"] else ""
        out.append(_row(f"  {c['id']}", f"{c['kind']:<10} mode={c['mode']}{target}{verbs}"))
    for note in r["notes"]:
        out.append(_row("  sensor", note))
    out.append("")

    out.append("  EVENTS")
    out.append(_row("actions decided", _listed(r["verbs"])))
    out.append(_row("actions taken on the training", _listed(r["verbs_applied"])))
    for b in r["breaches"]:
        inputs = ", ".join(f"{k}={v:g}" for k, v in b["inputs"].items())
        held = b["suppressed_by"]
        verdict = (
            "applied"
            if b["honoured"]
            else f"recorded only ({_HELD_BY.get(held, held) if held else 'mode ' + b['mode']})"
        )
        out.append(
            _row(f"  {b['verb']} @ step {b['step']}", f"{b['controller']} saw {inputs}  -> {verdict}")
        )
        if b["cause"]:
            out.append(_row("    cause", b["cause"]))
    out.append(_row("knob changes applied", _listed(r["applied_writes"])))
    out.append(_row("knob changes held, not applied", _listed(r["shadow_writes"])))
    out.append(_row("decisions held back, by reason", _held(r["suppressions"])))
    clip = r["grad_clip"]
    if clip["owner"] == "actuator":
        out.append(
            _row(
                "gradient clip",
                f"actuator-owned, L{clip['norm_type']:g} bound={clip['max_norm']:.3f}, "
                f"clipped {clip['clips']}x, last raw={clip['last_raw_norm']:.4f} -> "
                f"applied {clip['last_applied_norm']:.4f}"
                + (f" via {clip['applied_through']}" if clip["applied_through"] else ""),
            )
        )
    out.extend(_interlock_rows(r["interlock"]))
    if r["restart_from"]:
        out.append(_row("cooperative restart from", r["restart_from"]))
    for restart in r["batch_restarts"]:
        out.append(
            _row(
                "batch search restarted",
                f"out of memory; training and every check began again at step "
                f"{restart['to_step']} on a per-device batch of "
                f"{restart['per_device_train_batch_size']} (audit branch {restart['branch_id']})",
            )
        )
    out.append("")

    out.append("  SENSORS")
    for name, count in r["signal_readings"].items():
        out.append(_row(f"  {name}", f"{count} readings reached a controller"))
    for name, q in r["qualified_signals"].items():
        # The gate as it was *re-run* here, not as the recipe declared it.
        out.append(_row(f"  {name} gate", f"{q['reason']} (probe={q['probe']})"))
    for name, diagnostic in r["sensor_diagnostics"].items():
        if diagnostic:
            out.append(_row(f"  {name} last verdict", _listed(diagnostic)))
    anchor = r["anchor"]
    if anchor is not None:
        out.append(
            _row(
                "  anchor",
                f"weight {anchor['lam_in_force']:.4f} x drift {anchor['last_drift']:.3e} = "
                f"{anchor['last_contribution']:.3e} added to the training loss "
                f"({anchor['probe_forwards']} probe passes counted in the gradient; drift "
                f"measured against {anchor['reference_source']})",
            )
        )
        per_probe = anchor["last_per_probe"]
        if per_probe:
            # The attribution, not just the mean. ``actuator.sensors.drift`` keeps
            # per-probe values because the mean stays plausible under a permuted
            # probe set — a spread this wide is the only visible symptom of a
            # cache that is not indexed the way the probes are ordered.
            out.append(
                _row(
                    "    per probe",
                    f"min={min(per_probe):.3e} max={max(per_probe):.3e} "
                    f"over {len(per_probe)} probes"
                    + (f", non-finite on {anchor['last_step']}" if anchor["non_finite"] else ""),
                )
            )
    out.append("")

    out.append("  VERDICT")
    out.append(_row("final knobs", _listed({k: round(v, 5) for k, v in r["knobs"].items()})))
    out.append(_row("decision records", r["decision_records"]))
    out.append(_row("audit rows", r["audit_rows"]))
    out.append(_row("event-ordering violations", r["ordering_violations"] or "none"))
    out.append(_row("tree violations", r["tree_violations"] or "none"))
    # The substrate this run actually stood on. A seam report that is computed and
    # attached to nothing is a version claim nobody can check afterwards.
    seams = r["seams"]
    out.append(
        _row(
            "library versions checked",
            ", ".join(f"{k} {v}" for k, v in sorted(seams["versions"].items())),
        )
    )
    if seams["drifted"]:
        # Reachable only under ACTUATOR_TRL_ALLOW_UNPINNED: the import-time check
        # raises otherwise. A run that overrode the pins must say which ones on the
        # receipt, or the override is invisible to whoever reads the record later.
        out.append(
            _row(
                "  OUTSIDE the tested versions",
                ", ".join(
                    f"{name} (pinned {seams['pinned'].get(name, '?')})"
                    for name in seams["drifted"]
                ),
            )
        )
    if r["audit_path"]:
        out.append(_row("audit log", r["audit_path"]))
    out.append("=" * width)
    return "\n".join(out)
