"""The thermostat, live, on a plant that costs nothing: ``python -m actuator.contract.simdemo``.

**This is a SIMULATION and says so on every surface.** The plant is a synthetic
first-order-plus-dead-time system (:class:`actuator.contract._sim.FOPDTPlant`),
not a model; the qualification evidence is synthetic and labelled; the run's
leverage is declared ``adversarial`` for the simulation, which has no training
objective to classify; no capability claim of any kind is made. What is *real* is the control machinery — the same
contract, preflight, staged knob barrier, audit log, checkpointing and rollback
that every host crosses — exercised end to end with nothing faked:

  WARM       a PRBS exciter owns the knob and drives the plant so the run has
             evidence to identify from. The PI node is *dormant* — same graph,
             different phase window.
  SHADOW     the PI wakes at the phase boundary in shadow: the full pipeline
             runs, records show what would have been applied, the plant never
             feels it.
  PROMOTE    the operator moves the PI to ACTIVE, audited; the controller's
             memory (previous error, EMA) is reset so its first active tick
             does not step, and from here every accepted write actually reaches the plant —
             through the host's staged barrier, after slew and bounds.
  BREACH     a scripted capability cliff trips the guardrail, which escalates
             halt -> rollback. The run rewinds to the last good checkpoint, the
             audit forks a branch, and history keeps its seq.

This module is that journey as an ordinary installed command — argparse,
``--out``, no patching — because the only honest live demonstration of the
differentiator should not require editing module state to run.

Stdlib-only, like everything in ``actuator/contract``
(``tests/test_import_purity.py`` enforces it).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from actuator.contract import (
    ShadowMode,
    build,
    ordering_violations,
    tree_violations,
)
from actuator.contract._sim import FOPDTPlant
from actuator.contract.simhost import SimulatedPlantHost

TOTAL_STEPS = 1200
PROMOTE_AT = 520
CLIFF_AT = 900

PLANT_ID = "simulated-fopdt-plant"
RECORD_FILE = "simdemo.jsonl"

#: Synthetic qualification evidence, generated once (seeded) so the
#: pair genuinely co-moves step to step: innovations rho = -0.940, p = 1.9e-06,
#: n = 13 — the sensor gate, recomputed at preflight, passes on the differences,
#: not on a shared trend. Bound to the synthetic plant it claims, and labelled:
#: nothing here says a real model's sensor was qualified.
_SYNTHETIC_SAMPLES: dict = {
    "sensor": [1.0, 0.7945, 0.5834, 0.2996, 0.036, -0.0144, -0.1756,
               -0.4382, -0.6234, -0.8287, -1.0176, -1.2434, -1.4349, -1.523],
    "target": [0.05, 0.2219, 0.4026, 0.6635, 0.9127, 0.9635, 1.1098,
               1.3423, 1.4941, 1.6783, 1.8605, 2.051, 2.2224, 2.3055],
    "plant": {"model": PLANT_ID, "run_id": "simdemo-synthetic-fixture"},
}


def build_recipe() -> dict:
    """The recipe's YAML shape, as a dict — one graph, phase-scoped."""

    def qualification(probe: str) -> dict:
        return {
            "probe": f"synthetic-plant:{probe}",
            "samples": {k: list(v) if isinstance(v, list) else dict(v)
                        for k, v in _SYNTHETIC_SAMPLES.items()},
        }

    return {
        # The run declares its leverage because the contract door fails closed:
        # undeclared leverage caps a feedback controller at guard, exactly as an
        # unqualified sensor does, and a promotion to
        # active re-runs that gate. The plant is the synthetic FOPDT system, so
        # there is no real training objective to classify: the declaration exists
        # so the contract can be exercised end to end and claims nothing about
        # any model — the same footing as the conformance batteries.
        "run": {"id": "simdemo", "objective_leverage": "adversarial"},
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
                "description": "the simulated plant's PV",
                "qualified": True,
                "qualification": qualification("probe/drift"),
            },
            "probe/quality": {
                "mode": "host",
                "reduce": "rank0",
                "unit": "capability loss (lower is better)",
                "qualified": True,
                "qualification": qualification("probe/quality"),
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
                "subscribe": {
                    "cadence": "1step",
                    "inputs": {"probe/drift": {"max_staleness": "2step"}},
                },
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


def build_host(out_dir: Path) -> SimulatedPlantHost:
    plant = FOPDTPlant(a1=0.85, b0=0.10, y0=1.5, noise_sigma=1e-3, seed=7, y_max=50.0)
    return SimulatedPlantHost(
        plant=plant,
        signals={
            "probe/drift": SimulatedPlantHost.pv,
            "probe/quality": SimulatedPlantHost.quality_cliff(CLIFF_AT),
        },
        knob="loss.kl_weight",
        checkpoint_dir=out_dir / "ckpt",
        auto_checkpoint_every=200,
        host_id=PLANT_ID,
    )


def _row(label: str, value: object) -> str:
    return f"  {label:<34} {value}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m actuator.contract.simdemo",
        description=(
            "Run the closed-loop journey on a SIMULATED plant: warm PRBS "
            "excitation, shadow control, an audited promotion to active, the "
            "staged knob barrier, checkpointing, and a guardrail-driven "
            "rollback. No model, no download, no GPU — and no claim beyond "
            "what the record shows."
        ),
    )
    parser.add_argument(
        "--out",
        default="actuator-simdemo",
        help=(
            "run directory for the append-only record and checkpoints "
            "(default: ./actuator-simdemo). An existing record is never "
            "overwritten; point --out somewhere fresh instead."
        ),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.ERROR, format="[actuator] %(name)s: %(message)s")

    out_dir = Path(args.out).expanduser()
    record = out_dir / RECORD_FILE
    if record.exists():
        print(
            f"REFUSED: {record} already holds a run's append-only record, and "
            f"audit history is never rewritten. Pass --out with a "
            f"fresh directory. Nothing was run."
        )
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    host = build_host(out_dir)
    assembly = build(build_recipe(), host=host, audit_path=record)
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

    records = session.audit.records()
    applied_active = 0
    shadow_writes = 0
    suppressions: dict[str, int] = {}
    for r in records:
        for w in r.writes:
            if w.suppressed_by is None and r.controller_id == "anchor_pi":
                applied_active += 1
            elif w.suppressed_by is not None:
                shadow_writes += 1
                suppressions[w.suppressed_by] = suppressions.get(w.suppressed_by, 0) + 1

    print()
    print("=" * 74)
    print("  Actuator simdemo — a SIMULATION, end to end")
    print("=" * 74)
    print(_row("what this is", "a synthetic FOPDT plant under the real contract"))
    print(_row("what this is NOT", "a model; no capability claim is made"))
    print(_row("qualification evidence", "synthetic, labelled, bound to the sim plant;"))
    print(_row("", "the innovations gate was re-run at preflight"))
    print(_row("objective leverage", "declared adversarial for the simulation; no "
                                      "objective to classify"))
    print()
    print(_row("preflight", "PASS" if assembly.report.ok else "REFUSED"))
    print(_row("steps run / budget", f"{result.steps} / {TOTAL_STEPS}"))
    print(_row("terminal status", result.status))
    print(_row("warm excitation", "PRBS owned the knob in phase 'warm'"))
    if promoted:
        print(_row("promotion",
                   f"anchor_pi {promoted['from']} -> {promoted['to']} at step "
                   f"{PROMOTE_AT} (audited; memory reset="
                   f"{promoted['integral_reset']})"))
    print(_row("active writes applied", f"{applied_active} — through the staged "
                                        f"knob barrier (slew, bounds)"))
    print(_row("withheld writes", f"{shadow_writes} recorded, never silent "
                                  f"({dict(sorted(suppressions.items()))})"))
    print(_row("checkpoints saved", len(result.checkpoints)))
    print(_row("rollbacks", len(result.rollbacks)))
    for rb in result.rollbacks:
        print(_row("  rewound", f"step {rb['from_step']} -> {rb['to_step']} "
                                f"({rb['ckpt']})"))
        print(_row("  audit branch", f"{rb['parent_branch']} -> {rb['branch_id']}"))
    print(_row("event-ordering violations", ordering_violations(session.bus) or "none"))
    print(_row("tree violations",
               tree_violations(records, session.audit.tree) or "none"))
    print()
    print(_row("record (append-only)", record))
    print(_row("checkpoints", out_dir / "ckpt"))
    print(_row("wall time", f"{elapsed:.2f}s"))
    print("=" * 74)

    sample = next(
        (r for r in records
         if r.controller_id == "anchor_pi" and r.mode == "active" and r.writes),
        None,
    )
    if sample is not None:
        print()
        print("  ONE APPLIED DECISION RECORD, IN FULL")
        print(json.dumps(sample.as_dict(), indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
