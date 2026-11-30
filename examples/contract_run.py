"""The contract demo: a simulated training run driven entirely through the AHC.

Config in, receipts out. Nothing in this file *imports* ``actuator.core`` — that is
the point of the exercise, the same wall ``tests/contract/test_import_wall.py`` holds
the contract package to by AST. The receipt does read two things past the contract to
print them (the host's knob value, the tuned gains on the PI node); they are reads,
they are labelled, and the *wall* is about imports. Saying "nothing here reaches past
the contract" would have been the stronger and false claim.

What the scenario shows, in one run:

  WARM       a PRBS exciter owns lambda and drives the plant so the run has
             evidence to identify from. The PI node is *dormant* — same graph,
             different phase window.
  RAMP       lambda hands over to the PI node at the phase boundary. The PI starts
             in SHADOW: the full pipeline runs, records show what would have been
             applied, and the plant never feels it.
  PROMOTE    at the promotion step the operator moves the PI to ACTIVE. The
             controller's memory (previous error, EMA) is reset so its first
             active tick does not step, and the reset is audited.
  BREACH     a scripted capability cliff trips the probe-cliff guardrail, which
             escalates halt -> rollback. The run rewinds to the last good
             checkpoint, the audit forks a branch, and history keeps its seq.

Run:  python examples/contract_run.py
Out:  examples/out/contract_run.jsonl   (append-only audit, gitignored)
      a plain-text receipt on stdout
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from actuator.contract import (
    EventType,
    ShadowMode,
    build,
    ordering_violations,
    tree_violations,
)
from actuator.contract._sim import FOPDTPlant
from actuator.contract.simhost import SimulatedPlantHost

OUT_DIR = Path(__file__).resolve().parent / "out"
AUDIT_PATH = OUT_DIR / "contract_run.jsonl"

TOTAL_STEPS = 1200
PROMOTE_AT = 520
CLIFF_AT = 900

# ===========================================================================
# The recipe — the shape of a recipe YAML, as a dict
# ===========================================================================

RECIPE: dict = {
    # `objective_leverage` for the same reason the conformance batteries declare
    # it: this demo promotes its PI to `active`, and the contract door fails
    # closed — undeclared leverage caps feedback at guard, exactly as an
    # unqualified sensor would (and promotion re-runs that gate). The plant is a declared simulation; no claim is made about any
    # real objective. The demo exercises the contract, and the contract needs a
    # declared adversarial pairing to exist — not a true one.
    "run": {"id": "contract-demo", "objective_leverage": "adversarial"},
    "budget": {"total_optimizer_steps": TOTAL_STEPS},
    "phases": {
        "mode": "end_fraction",
        "spec": [["warm", 0.25], ["ramp", 0.95], ["gate", 1.0]],
    },
    "signals": {
        "probe/drift": {
            "mode": "host",
            "reduce": "mean",
            "unit": "l2",
            "description": "hidden-state drift vs the reference model",
            "qualified": True,
            # The qualification gate is re-run from these samples at preflight, on
            # every host: a `qualified` boolean is a claim, and the contract honours
            # only the recomputation. Synthetic plant, synthetic evidence, labelled —
            # and the gate correlates INNOVATIONS and the samples carry the plant
            # they were measured on, so a pair that merely trends together (two
            # linear ramps, say) is refused as co-trending.
            # These series genuinely co-move step to step (innovations
            # rho = -0.940, p = 1.9e-06, n = 13).
            "qualification": {
                "probe": "synthetic-plant:probe/drift",
                "samples": {
                    "sensor": [1.0, 0.7945, 0.5834, 0.2996, 0.036, -0.0144,
                               -0.1756, -0.4382, -0.6234, -0.8287, -1.0176,
                               -1.2434, -1.4349, -1.523],
                    "target": [0.05, 0.2219, 0.4026, 0.6635, 0.9127, 0.9635,
                               1.1098, 1.3423, 1.4941, 1.6783, 1.8605, 2.051,
                               2.2224, 2.3055],
                    "plant": {"model": "simulated-plant",
                              "run_id": "contract-demo-fixture"},
                },
            },
        },
        "probe/quality": {
            "mode": "host",
            "reduce": "rank0",
            "unit": "capability loss (lower is better)",
            "qualified": True,
            "qualification": {
                "probe": "synthetic-plant:probe/quality",
                "samples": {
                    "sensor": [1.0, 0.7945, 0.5834, 0.2996, 0.036, -0.0144,
                               -0.1756, -0.4382, -0.6234, -0.8287, -1.0176,
                               -1.2434, -1.4349, -1.523],
                    "target": [0.05, 0.2219, 0.4026, 0.6635, 0.9127, 0.9635,
                               1.1098, 1.3423, 1.4941, 1.6783, 1.8605, 2.051,
                               2.2224, 2.3055],
                    "plant": {"model": "simulated-plant",
                              "run_id": "contract-demo-fixture"},
                },
            },
        },
    },
    "knobs": {
        "loss.kl_weight": {
            "min": 0.0,
            "max": 5.0,
            "max_delta": "0.25/apply",
            "deadband": 1e-3,
            "default": 0.0,
            "description": "anchor loss weight (lambda)",
            # Two owners, disjoint windows, ONE graph.
            "writers": [
                {"controller": "prbs", "phases": ["warm"]},
                {"controller": "anchor_pi", "phases": ["ramp", "gate"]},
            ],
        }
    },
    "controllers": {
        "prbs": {
            "kind": "exciter",
            "mode": "active",
            "phases": ["warm"],
            "knob": "loss.kl_weight",
            "window_phase": "warm",
            "window_frac": 1.0,
            "level_lo": 0.0,
            "level_hi": 3.0,
            "min_hold_steps": 8,
            "max_hold_steps": 25,
            "seed": 20260810,
        },
        "plant_id": {
            "kind": "tuner",
            "mode": "active",
            "phases": ["ramp", "gate"],
            "measurement": "signal:probe/drift",
            "knob": "loss.kl_weight",
            "targets": ["anchor_pi"],
            "retune_every": 25,
            "forgetting_factor": 0.97,
            "initial_covariance": 1000.0,
            "simc": {"tau_c_multiplier": 2.0, "k_p_max": 50.0, "k_i_max": 10.0},
            "gate": {"pv_hi": 3.0, "pv_lo": 0.0, "u_max": 5.0},
        },
        "anchor_pi": {
            "kind": "pi",
            # Starts SHADOW; promoted to ACTIVE mid-run (the adoption ladder).
            "mode": "shadow",
            "phases": ["ramp", "gate"],
            "measurement": "signal:probe/drift",
            "knob": "loss.kl_weight",
            "k_p": 1.2,
            "k_i": 0.25,
            "bounds": [0.0, 5.0],
            "slew": 0.5,
            "action": "reverse",
            "setpoint": {"kind": "absolute", "value": 0.5},
            "subscribe": {"cadence": "1step", "inputs": {"probe/drift": {"max_staleness": "2step"}}},
        },
        "probe_cliff": {
            "kind": "guardrail",
            "mode": "guard",
            "observes": "signal:probe/quality",
            "predicate": {"kind": "best_seen_delta", "delta": 0.45},
            "halt_patience": 2,
            "rollback_patience": 1,
            "halt_max_checks": 3,
            "auto_resume": False,
            "initial_state": "armed",
            "runs_after": ["anchor_pi"],
            "verbs": ["halt", "rollback"],
            "subscribe": {"cadence": "1step", "patience": 1, "cooldown": "50step"},
        },
    },
    "plant_id_gate": {"tier": "retune"},
}


def build_host(checkpoint_dir: Path) -> SimulatedPlantHost:
    plant = FOPDTPlant(a1=0.85, b0=0.10, y0=1.5, noise_sigma=1e-3, seed=7, y_max=50.0)
    return SimulatedPlantHost(
        plant=plant,
        signals={
            "probe/drift": SimulatedPlantHost.pv,
            "probe/quality": SimulatedPlantHost.quality_cliff(CLIFF_AT),
        },
        knob="loss.kl_weight",
        checkpoint_dir=checkpoint_dir,
        auto_checkpoint_every=200,
        host_id="simulated-plant",
    )


def main() -> int:
    logging.basicConfig(level=logging.ERROR, format="[actuator] %(name)s: %(message)s")
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if AUDIT_PATH.exists():
        AUDIT_PATH.unlink()

    host = build_host(OUT_DIR / "ckpt")
    assembly = build(RECIPE, host=host, audit_path=AUDIT_PATH)
    session = assembly.session

    promoted: dict = {}

    def on_step(step: int, outcome) -> None:
        if step == PROMOTE_AT and not promoted:
            promoted.update(
                session.set_mode(
                    "anchor_pi",
                    ShadowMode.ACTIVE,
                    reason="shadow records tracked the plant since the phase boundary",
                    actor="operator",
                    step=step,
                )
            )

    result = host.run(session, steps=TOTAL_STEPS, on_step=on_step)
    session.audit.close()
    elapsed = time.perf_counter() - started

    _receipt(assembly, host, result, promoted, elapsed)
    return 0


# ===========================================================================
# Receipt
# ===========================================================================


def _row(label: str, value: object) -> str:
    return f"  {label:<32} {value}"


def _receipt(assembly, host, result, promoted, elapsed) -> None:
    session = assembly.session
    records = session.audit.records()
    rows = session.audit.rows()

    applied: dict[str, list] = {}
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
    for r in records:
        for v in r.verbs:
            verbs[v.kind] = verbs.get(v.kind, 0) + 1

    retunes = [r for r in rows if r.get("kind") == "controller.retune"]
    refused = [r for r in rows if r.get("kind") == "gate.retune_refused"]
    after_events = {}
    for e in session.bus.events():
        if e.type.startswith("AFTER_") or e.type == EventType.CKPT_SAVED:
            after_events[e.type] = after_events.get(e.type, 0) + 1

    setpoint = 0.5
    tail = [t["y"] for t in result.trace[-150:]]
    tracking = sum(abs(y - setpoint) for y in tail) / max(1, len(tail))

    print()
    print("=" * 74)
    print("  Actuator — AHC v1 run receipt")
    print("=" * 74)
    print(_row("run", session.run_id))
    print(_row("host", host.host_id))
    print(_row("transport", session.capabilities.transport))
    print(_row("steps run / budget", f"{result.steps} / {assembly.budget.total_optimizer_steps}"))
    print(_row("terminal status", result.status))
    print(_row("phases", assembly.phases.boundaries()))
    print()

    print("  PREFLIGHT")
    print(_row("verdict", "PASS" if assembly.report.ok else "REFUSED"))
    for f in assembly.report.findings:
        if f.severity != "note":
            print(_row(f"  {f.severity}", f"[{f.code}] {f.controller}"))
    print(_row("declared knobs", ", ".join(assembly.knobs.names)))
    print(_row("declared signals", ", ".join(assembly.signals.names)))
    print()

    print("  AUTHORITY  (one graph, phase-scoped ownership)")
    for name in assembly.knobs.names:
        spec = assembly.knobs.spec(name)
        for w in spec.writers:
            span = applied.get(w.controller, [])
            window = ",".join(w.phases or ("*",))
            reach = f"steps {span[0][0]}-{span[-1][0]}" if span else "never wrote"
            print(_row(f"  {name} <- {w.controller}", f"phases[{window}]  {reach}"))
    print()

    print("  SHADOW LADDER")
    for b in assembly.bindings:
        print(_row(f"  {b.controller_id}", f"{b.kind:<10} mode={b.mode}"))
    if promoted:
        print(_row("promotion", f"{promoted['from']} -> {promoted['to']} at step {PROMOTE_AT}"))
        print(_row("  memory reset", promoted["integral_reset"]))
        print(_row("  reason", promoted["reason"]))
    print(_row("shadow writes recorded", sum(shadowed.values())))
    print()

    print("  CONTROL")
    print(_row("setpoint", f"{setpoint:.3f} (absolute)"))
    print(_row("mean |tracking error| (tail)", f"{tracking:.4f}"))
    print(_row("final lambda", f"{host.knob_value('loss.kl_weight'):.4f}"))
    print(_row("SIMC retunes / gate-refused", f"{len(retunes)} / {len(refused)}"))
    print(_row("final gains", f"k_p={assembly.node('anchor_pi').config.k_p:.5f} "
                              f"k_i={assembly.node('anchor_pi').config.k_i:.6f}"))
    print()

    print("  GUARDRAILS AND VERBS")
    print(_row("verbs emitted", verbs or "none"))
    print(_row("after-events", after_events or "none"))
    print(_row("checkpoints saved", len(result.checkpoints)))
    print(_row("rollbacks", len(result.rollbacks)))
    for rb in result.rollbacks:
        print(_row("  rewound", f"step {rb['from_step']} -> {rb['to_step']} ({rb['ckpt']})"))
        print(_row("  branch", f"{rb['parent_branch']} -> {rb['branch_id']}"))
    print()

    print("  SUPPRESSIONS  (recorded, never silent)")
    for cause, n in sorted(suppression.items()):
        print(_row(f"  {cause}", n))
    print()

    print("  AUDIT")
    print(_row("decision records", len(records)))
    print(_row("rows (append-only)", len(rows)))
    print(_row("branches", len(assembly.session.audit.tree.branches())))
    print(_row("event-ordering violations", ordering_violations(session.bus) or "none"))
    print(_row("tree violations", tree_violations(records, session.audit.tree) or "none"))
    print(_row("audit log", f"{AUDIT_PATH}  ({AUDIT_PATH.stat().st_size // 1024} KB)"))
    print()
    print(_row("wall time", f"{elapsed:.2f}s"))
    print("=" * 74)

    sample = next(
        (r for r in records if r.controller_id == "anchor_pi" and r.writes), records[0]
    )
    print()
    print("  ONE DECISION RECORD, IN FULL")
    print(json.dumps(sample.as_dict(), indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
