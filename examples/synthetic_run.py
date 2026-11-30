#!/usr/bin/env python3
"""End-to-end Actuator kernel demo on a synthetic plant. No GPU, no torch.

What it shows, in one run:

  WARM       an ExciterStage drives PRBS into the plant; RLS identifies it.
  GATE       the plant-ID gate decides whether the controller may act at all, at
             the AUTHORIZE tier (scale-invariant K-SNR >= 3 AND actuator authority
             >= half the measured PV range). A failed gate degrades the run to
             `guard` instead of steering it. The same plant with no excitation is
             evaluated alongside, so the refusal is visible rather than asserted.
  STEER      one declared controller graph runs everything: an outer cascade
             governs the inner PI's setpoint, the PI drives the lambda knob, a
             TunerStage re-tunes the gains from the live RLS estimate at the RETUNE
             tier as the plant gain drifts ~400x, a saturation tripwire watches the
             knob and a probe-cliff guardrail watches quality.
  PROBE      six declared re-identification windows inside STEER, 60 steps each,
             one every 240: the knob passes from the PI to the same ExciterStage
             that ran WARM (phase-scoped ownership), with a PRBS sized around
             the knob the loop held when the window opened. The RETUNE gate
             retunes only when tau is identified, and a regulating loop does not
             excite its plant, so without these windows the gains stop following
             the drift and the loop goes unstable.
  BREACH     a scripted quality cliff late in the run trips the probe-cliff
             guardrail, so the trace contains real HALT/ROLLBACK verbs rather than
             an empty guardrail section.

Everything is assembled from the RECIPE dict below.

Run:  python examples/synthetic_run.py
Out:  examples/out/synthetic_run.jsonl   (gitignored)
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from pathlib import Path

from actuator.core.budget import StepBudget
from actuator.core.cascade import CascadeConfig, CascadeNode
from actuator.core.excite import PRBSExciter
from actuator.core.gates import GateStatistic, GateTier, passes_plant_id_gate
from actuator.core.graph import (
    CascadeStage,
    ControllerGraph,
    ExciterStage,
    GuardrailStage,
    NonFinitePolicy,
    PIStage,
    TunerStage,
)
from actuator.core.guardrail import (
    AbsoluteThreshold,
    BestSeenDelta,
    GuardrailConfig,
    GuardrailNode,
    Latch,
    WindowDutyCycle,
)
from actuator.core.ident import RLSEstimator
from actuator.core.phases import PhaseSchedule
from actuator.core.pi import PIConfig, PINode
from actuator.core.setpoint import Setpoint
from actuator.core.tuning import SIMCTuner

# ===========================================================================
# Recipe (the demo's whole configuration, in one dict)
# ===========================================================================

RECIPE: dict = {
    "budget": {"total_optimizer_steps": 2000},
    "phases": [
        ("warm", 0.15),
        ("steer_1", 0.27), ("probe_1", 0.30),
        ("steer_2", 0.39), ("probe_2", 0.42),
        ("steer_3", 0.51), ("probe_3", 0.54),
        ("steer_4", 0.63), ("probe_4", 0.66),
        ("steer_5", 0.75), ("probe_5", 0.78),
        ("steer_6", 0.84), ("probe_6", 0.87),
        ("steer", 0.95), ("gate", 1.0),
    ],
    "excitation": {
        "level_lo": 0.0, "level_hi": 5.0,
        "min_hold_steps": 8, "max_hold_steps": 25, "seed": 20260810,
    },
    # The PROBE windows: PRBS between these multiples of the knob the loop holds
    # when a window opens, so the plant is excited around its operating point.
    "probe_excitation": {
        "level_scale": (0.5, 1.5),
        "min_hold_steps": 8, "max_hold_steps": 25, "seed": 20260811,
    },
    # Two forgetting factors, one estimator: WARM identifies a stationary plant
    # (batch-optimal, lambda_f = 1.0), STEER tracks a drifting one.
    "identification": {
        "warm_forgetting_factor": 1.0,
        "steer_forgetting_factor": 0.97,
        "initial_covariance": 1000.0,
    },
    "tuning": {
        "tau_c_multiplier": 2.0, "retune_every": 25,
        "k_p_min": 1e-4, "k_p_max": 50.0, "k_i_min": 1e-6, "k_i_max": 10.0,
    },
    "controller": {
        "law": "pi", "action": "reverse",
        "k_p": 1.2, "k_i": 0.25,
        "bounds": (0.0, 5.0), "slew": 0.25,
        "setpoint": {"kind": "absolute", "value": 0.50},
    },
    "cascade": {
        "k_p_outer": 0.25, "beta": 0.95, "update_interval": 25,
        "warmup_measurements": 5, "max_adjustment": 0.02,
        "inner_setpoint_min": 0.20, "inner_setpoint_max_multiplier": 2.0,
    },
    "guardrails": {
        "probe_cliff": {"delta": 0.45, "halt_patience": 3,
                        "rollback_patience": 3, "halt_max_checks": 5},
        "drift_ceiling": {"threshold": 3.0, "direction": "above",
                          "halt_patience": 3, "rollback_patience": 4},
        "saturation_tripwire": {
            "window": 100, "check_every": 25, "min_active_steps": 100,
            "sat_threshold": 0.30, "sat_ratio": 0.95,
            "post_fire_cooldown": 150, "second_fire_window": 600,
            "post_transition_mute": 25,
        },
    },
    # pv_hi / pv_lo are MEASURED from the WARM window, not declared: that is the
    # SETPOINT_CAL step of the appliance flow.
    "plant_id_gate": {"tier": "authorize"},
    "plant": {
        "a1": 0.85, "b0": 0.10, "y0": 0.0, "noise_sigma": 5e-4,
        "gain_drift_factor": 400.0, "seed": 7,
    },
    # A scripted quality cliff, so the guardrail section of the summary is real.
    "scenario": {"cliff_at_fraction": 0.75, "cliff_magnitude": 1.4},
}

OUT_DIR = Path(__file__).resolve().parent / "out"
OUT_PATH = OUT_DIR / "synthetic_run.jsonl"


# ===========================================================================
# The plant (a stand-in for a training run; stdlib only)
# ===========================================================================


class DriftingPlant:
    """y[t+1] = a1*y[t] + b0(t)*u[t] + noise, with b0 rising `factor`x."""

    def __init__(self, *, a1, b0, y0, noise_sigma, gain_drift_factor, seed,
                 drift_start, drift_steps):
        self.a1 = a1
        self.b0_nominal = b0
        self.y = y0
        self.noise_sigma = noise_sigma
        self.rng = random.Random(seed)
        self.log_factor = math.log(gain_drift_factor)
        self.drift_start = drift_start
        self.drift_steps = max(1, drift_steps)
        self.t = 0

    @property
    def b0(self) -> float:
        if self.t < self.drift_start:
            return self.b0_nominal
        frac = min(1.0, (self.t - self.drift_start) / self.drift_steps)
        return self.b0_nominal * math.exp(self.log_factor * frac)

    def step(self, u: float) -> float:
        noise = self.rng.gauss(0.0, self.noise_sigma)
        self.y = max(0.0, min(50.0, self.a1 * self.y + self.b0 * u + noise))
        self.t += 1
        return self.y


# ===========================================================================
# Assembly — one graph, every node in it
# ===========================================================================


def build_graph(recipe: dict, budget: StepBudget, phases: PhaseSchedule, rls, simc,
                *, pv_lo: float, pv_hi: float):
    c = recipe["controller"]
    lo, hi = c["bounds"]
    pi = PINode(
        PIConfig(
            k_p=c["k_p"], k_i=c["k_i"],
            output_min=lo, output_max=hi,
            max_decay=c["slew"], max_increase=c["slew"],
            action=c["action"],
        ),
        Setpoint.absolute(c["setpoint"]["value"]),
    )

    cc = recipe["cascade"]
    cascade = CascadeNode(
        CascadeConfig(
            enabled=True,
            outer_setpoint_beta=cc["beta"],
            k_p_outer=cc["k_p_outer"],
            inner_setpoint_min=cc["inner_setpoint_min"],
            inner_setpoint_max_multiplier=cc["inner_setpoint_max_multiplier"],
            max_adjustment=cc["max_adjustment"],
            update_interval=cc["update_interval"],
            warmup_measurements=cc["warmup_measurements"],
        ),
        inner_setpoint_base=c["setpoint"]["value"],
    )

    gc = recipe["guardrails"]["probe_cliff"]
    quality_guard = GuardrailNode(
        BestSeenDelta(delta=gc["delta"]),
        GuardrailConfig(
            halt_patience=gc["halt_patience"],
            rollback_patience=gc["rollback_patience"],
            halt_max_checks=gc["halt_max_checks"],
            initial_state="armed",
        ),
        node_id="probe_cliff",
    )
    dc = recipe["guardrails"]["drift_ceiling"]
    ceiling_guard = GuardrailNode(
        AbsoluteThreshold(threshold=dc["threshold"], direction=dc["direction"]),
        GuardrailConfig(
            halt_patience=dc["halt_patience"],
            rollback_patience=dc["rollback_patience"],
            initial_state="armed",
        ),
        node_id="drift_ceiling",
    )
    tw = recipe["guardrails"]["saturation_tripwire"]
    tripwire = GuardrailNode(
        WindowDutyCycle(output_max=hi, **tw),
        GuardrailConfig(
            halt_patience=1, rollback_patience=None, halt_max_checks=None,
            auto_resume=False, latch=Latch.PERMANENT, initial_state="armed",
        ),
        node_id="saturation_tripwire",
    )

    phase_names = [name for name, _ in recipe["phases"]]
    pe = recipe["probe_excitation"]
    # Re-armed with a PRBS sized to the operating point each time a window opens
    # (see main); the placeholder is never stepped outside a probe phase.
    probe_stage = ExciterStage(
        "probe",
        PRBSExciter(level_lo=0.0, level_hi=0.0, min_hold_steps=pe["min_hold_steps"],
                    max_hold_steps=pe["max_hold_steps"], seed=pe["seed"]),
        knob="lambda_kl", window_end_step=budget.total_optimizer_steps, window_frac=1.0,
        budget=budget, phases=tuple(n for n in phase_names if n.startswith("probe")),
    )

    t = recipe["tuning"]
    tuner = TunerStage(
        "plant_id", rls, simc,
        measurement="sensor:drift", knob="lambda_kl", targets=("anchor_pi",),
        retune_every=t["retune_every"], sampling_period=1.0,
        gate=True, pv_hi=pv_hi, pv_lo=pv_lo, u_max=hi,
        budget_free=True,
    )

    stages = [
        tuner,
        CascadeStage("probe_cascade", cascade, measurement="sensor:probe",
                     retargets="anchor_pi"),
        PIStage("anchor_pi", pi, measurement="sensor:drift", knob="lambda_kl",
                phases=tuple(n for n in phase_names if n.startswith("steer"))),
        probe_stage,
        GuardrailStage("probe_cliff", quality_guard, observes="sensor:quality",
                       runs_after=("anchor_pi",)),
        GuardrailStage("drift_ceiling", ceiling_guard, observes="sensor:drift",
                       runs_after=("anchor_pi",)),
        GuardrailStage("saturation_tripwire", tripwire, observes="node:anchor_pi",
                       derate_targets=("anchor_pi",)),
    ]
    graph = ControllerGraph(
        stages,
        knobs={"lambda_kl": 0.0},
        budget=budget,
        phases=phases,
        on_non_finite=NonFinitePolicy.HOLD,
    )
    return graph, pi, cascade, quality_guard, ceiling_guard, tripwire, tuner, probe_stage


# ===========================================================================
# Run
# ===========================================================================


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="[actuator] %(name)s: %(message)s")
    started = time.perf_counter()
    budget = StepBudget(**RECIPE["budget"])
    phases = PhaseSchedule(RECIPE["phases"], budget)
    warm_end = phases.boundary("warm")
    steer_end = phases.boundary("steer")

    plant = DriftingPlant(
        drift_start=warm_end,
        drift_steps=steer_end - warm_end,
        **RECIPE["plant"],
    )
    ident = RECIPE["identification"]
    prbs = PRBSExciter(**RECIPE["excitation"])
    warm_exciter = ExciterStage(
        "prbs", prbs, knob="lambda_kl", window_end_step=warm_end, window_frac=1.0,
        budget=budget,
    )
    warm_graph = ControllerGraph(
        [warm_exciter], knobs={"lambda_kl": 0.0}, budget=budget, phases=phases
    )

    rls = RLSEstimator(
        forgetting_factor=ident["warm_forgetting_factor"],
        initial_covariance=ident["initial_covariance"],
    )
    # A second estimator that never sees excitation — the counterfactual that shows
    # what the gate protects against (gains are plant-identified, never
    # transferred).
    unexcited_rls = RLSEstimator(
        forgetting_factor=ident["warm_forgetting_factor"],
        initial_covariance=ident["initial_covariance"],
    )
    t = RECIPE["tuning"]
    simc = SIMCTuner(
        tau_c_multiplier=t["tau_c_multiplier"],
        k_p_min=t["k_p_min"], k_p_max=t["k_p_max"],
        k_i_min=t["k_i_min"], k_i_max=t["k_i_max"],
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trace = OUT_PATH.open("w")
    seq = 0

    def emit(kind: str, step: int, payload: dict) -> None:
        nonlocal seq
        trace.write(
            json.dumps(
                {"seq": seq, "step": step, "kind": kind, "payload": payload},
                default=str,
            )
            + "\n"
        )
        seq += 1

    emit("provenance.manifest", 0, {
        "recipe": {k: v for k, v in RECIPE.items() if k != "plant"},
        "budget": budget.as_dict(),
        "phases": phases.boundaries(),
    })

    # ---- WARM: excite, identify, measure the achievable PV range ------------
    y_prev = None
    u_prev = None
    unexcited_y_prev = None
    unexcited_y = 1.0
    warm_pvs: list[float] = []
    warm_probes: list[float] = []
    for step in range(warm_end):
        phases.step(step)
        pv = plant.y
        if y_prev is not None:
            rls.update(pv, y_prev, u_prev)
        if unexcited_y_prev is not None:
            unexcited_rls.update(unexcited_y, unexcited_y_prev, 0.0)
        unexcited_y_prev = unexcited_y
        unexcited_y = max(0.0, RECIPE["plant"]["a1"] * unexcited_y)

        decision = warm_graph.step({}, step=step)
        lam = decision.knobs["lambda_kl"]
        warm_pvs.append(pv)
        warm_probes.append(1.0)
        emit("sensor.frame", step, {"phase": "warm", "drift": pv, "lambda": lam,
                                    "prbs_active": warm_exciter.is_active(step)})
        y_prev, u_prev = pv, lam
        plant.step(lam)

    # ---- the gate, once, at the WARM boundary ------------------------------
    fopdt = rls.get_fopdt_params(sampling_period=1.0)
    u_max = RECIPE["controller"]["bounds"][1]
    pv_lo, pv_hi = min(warm_pvs), max(warm_pvs)
    gate_passed, gate_diag = passes_plant_id_gate(
        rls, fopdt, pv_hi=pv_hi, pv_lo=pv_lo, u_max=u_max, tier=GateTier.AUTHORIZE
    )
    cf_passed, cf_diag = passes_plant_id_gate(
        unexcited_rls, unexcited_rls.get_fopdt_params(sampling_period=1.0),
        pv_hi=pv_hi, pv_lo=pv_lo, u_max=u_max, tier=GateTier.AUTHORIZE,
    )
    unnormalized_passed, unnormalized_diag = passes_plant_id_gate(
        rls, fopdt, pv_hi=pv_hi, pv_lo=pv_lo, u_max=u_max,
        tier=GateTier.AUTHORIZE, statistic=GateStatistic.UNNORMALIZED,
    )
    controller_mode = "active" if gate_passed else "guard"
    emit("gate.plant_id", warm_end, {
        "passed": gate_passed, "mode": controller_mode, "fopdt": fopdt,
        "measured_pv_range": [pv_lo, pv_hi],
        "without_excitation": {"passed": cf_passed, **cf_diag},
        "under_unnormalized_statistic": {"passed": unnormalized_passed, **unnormalized_diag},
        **gate_diag,
    })

    # Track the drifting plant from here on.
    rls.forgetting_factor = ident["steer_forgetting_factor"]

    graph, pi, cascade, quality_guard, ceiling_guard, tripwire, tuner, probe_stage = (
        build_graph(RECIPE, budget, phases, rls, simc, pv_lo=pv_lo, pv_hi=pv_hi)
    )
    graph.knobs["lambda_kl"] = warm_graph.knobs["lambda_kl"]
    for diagnostic in graph.wiring_diagnostics:
        emit("wiring.diagnostic", warm_end, diagnostic)

    resolved = cascade.calibrate_from_warm(warm_probes)
    emit("setpoint.resolved", warm_end, {
        "node": cascade.node_id, "value": resolved.display, "kind": resolved.kind,
        "provenance": dict(resolved.provenance),
    })

    # ---- STEER -------------------------------------------------------------
    steer_errors: list[float] = []
    verbs: list[str] = []
    halted_at: int | None = None
    event_kinds: dict[str, int] = {}
    cliff_step = int(warm_end + RECIPE["scenario"]["cliff_at_fraction"] * (steer_end - warm_end))
    best_quality = 0.0

    pe = RECIPE["probe_excitation"]
    windows_opened = 0
    for step in range(warm_end, steer_end):
        previous_phase = phases.current_phase
        phases.step(step)
        if phases.current_phase.startswith("probe") and phases.current_phase != previous_phase:
            # A window opens: size the PRBS around the knob the loop holds now.
            windows_opened += 1
            held = graph.knobs["lambda_kl"]
            lo_scale, hi_scale = pe["level_scale"]
            probe_stage.exciter = PRBSExciter(
                level_lo=lo_scale * held, level_hi=hi_scale * held,
                min_hold_steps=pe["min_hold_steps"], max_hold_steps=pe["max_hold_steps"],
                seed=pe["seed"] + windows_opened,
            )
            emit("probe.window", step, {"phase": phases.current_phase, "around": held,
                                        "levels": [lo_scale * held, hi_scale * held]})
        pv = plant.y
        probe = 1.0 - 0.00035 * (step - warm_end)
        # A scripted capability cliff: the probe-cliff guardrail's PV.
        quality = 0.05 if step < cliff_step else RECIPE["scenario"]["cliff_magnitude"]
        best_quality = max(best_quality, quality)

        decision = graph.step(
            {"drift": pv, "probe": probe, "quality": quality}, step=step
        )
        for record in decision.records:
            emit("controller.decision", step, record)
        for event in decision.events:
            kind = event.get("kind", "event")
            event_kinds[kind] = event_kinds.get(kind, 0) + 1
            emit(kind, step, event)
        if decision.verbs:
            verbs.extend(decision.verbs)
            if halted_at is None:
                halted_at = step
            emit("verb.requested", step, {"verbs": list(decision.verbs)})

        # The knob the plant actually sees. In guard mode the kernel computes the
        # full pipeline and the host applies nothing; the kernel has no mode
        # concept, so the host enforces it here (the contract layer owns the
        # shadow ladder).
        lam = decision.knobs.get("lambda_kl", graph.knobs["lambda_kl"])
        applied = lam if controller_mode == "active" else 0.0
        steer_errors.append(abs(pv - pi.setpoint.display))
        plant.step(applied)

    # ---- GATE phase: evaluation only ---------------------------------------
    for step in range(steer_end, budget.total_optimizer_steps):
        phases.step(step)
        emit("sensor.frame", step, {"phase": "gate", "drift": plant.y, "lambda": 0.0})
        plant.step(0.0)

    emit("run.summary", budget.total_optimizer_steps, {
        "retunes": tuner.retunes,
        "retunes_refused": tuner.refused,
        "event_kinds": event_kinds,
        "verbs": verbs,
        "final_gains": {"k_p": pi.config.k_p, "k_i": pi.config.k_i},
        "graph_state": graph.state_dict(),
    })
    trace.close()

    elapsed = time.perf_counter() - started
    _print_summary(
        budget=budget, phases=phases, gate=(gate_passed, gate_diag),
        counterfactual=(cf_passed, cf_diag),
        unnormalized=(unnormalized_passed, unnormalized_diag),
        measured_range=(pv_lo, pv_hi), pi=pi, cascade=cascade,
        quality_guard=quality_guard, ceiling_guard=ceiling_guard, tripwire=tripwire,
        tuner=tuner, steer_errors=steer_errors, event_kinds=event_kinds, verbs=verbs,
        halted_at=halted_at, plant=plant, mode=controller_mode, elapsed=elapsed,
        events=seq,
    )
    return 0


def _row(label: str, value: object) -> str:
    return f"  {label:<28} {value}"


def _print_summary(**k) -> None:
    gate_passed, gate_diag = k["gate"]
    cf_passed, cf_diag = k["counterfactual"]
    unnormalized_passed, unnormalized_diag = k["unnormalized"]
    errors = k["steer_errors"]
    mean_err = sum(errors) / len(errors) if errors else float("nan")
    tail = errors[-200:] if len(errors) >= 200 else errors
    tail_err = sum(tail) / len(tail) if tail else float("nan")
    b0_nominal = RECIPE["plant"]["b0"]

    def stat(value):
        return "unavailable" if value is None else f"{value:.3f}"

    print()
    print("=" * 72)
    print("  Actuator kernel — synthetic closed-loop run")
    print("=" * 72)
    print(_row("steps", k["budget"].total_optimizer_steps))
    print(_row("phase boundaries", k["phases"].boundaries()))
    print(_row("plant gain drift",
               f"K: {b0_nominal / 0.15:.3f} -> {k['plant'].b0 / 0.15:.1f} "
               f"({RECIPE['plant']['gain_drift_factor']:.0f}x)"))
    print()
    print("  PLANT ID GATE  (tier=authorize, scale-invariant statistic)")
    print(_row("verdict", "PASS -> active" if gate_passed else "FAIL -> guard"))
    print(_row("K_snr (>= 3 required)", stat(gate_diag["K_snr"])))
    print(_row("K_hat", f"{gate_diag['K_hat']:.4f}"))
    print(_row("authority / half-range",
               f"{gate_diag['authority']:.3f} / {0.5 * abs(gate_diag['pv_range']):.3f}"))
    print(_row("measured PV range",
               f"[{k['measured_range'][0]:.3f}, {k['measured_range'][1]:.3f}]"))
    print(_row("same plant, no excitation",
               f"{'PASS' if cf_passed else 'FAIL'} (K_snr={stat(cf_diag['K_snr'])})"))
    print(_row("under unnormalized statistic",
               f"{'PASS' if unnormalized_passed else 'FAIL'} "
               f"(K_snr={stat(unnormalized_diag['K_snr'])})"))
    print(_row("controller mode", k["mode"]))
    print()
    print("  CONTROL")
    print(_row("setpoint (inner, final)", f"{k['pi'].setpoint.display:.4f}"))
    print(_row("setpoint source", k["pi"].setpoint.provenance.get("source", "declared")))
    print(_row("outer setpoint", f"{k['cascade'].outer_setpoint_value:.4f} "
                                 f"({k['cascade'].outer_setpoint.kind})"))
    print(_row("cascade adjustment",
               f"{k['cascade'].effective_inner_setpoint() - 0.50:+.4f}"))
    print(_row("mean |tracking error|", f"{mean_err:.4f}"))
    print(_row("mean |error| last 200", f"{tail_err:.4f}"))
    print(_row("SIMC retunes / refused",
               f"{k['tuner'].retunes} / {k['tuner'].refused}"))
    print(_row("final gains", f"k_p={k['pi'].config.k_p:.5f} k_i={k['pi'].config.k_i:.6f}"))
    print(_row("final slew limit", f"{k['pi'].config.max_increase:.5f}"))
    print()
    print("  GUARDRAILS")
    print(_row("probe_cliff state", k["quality_guard"].state.value))
    print(_row("probe_cliff oscillations", k["quality_guard"].oscillations))
    print(_row("drift_ceiling state", k["ceiling_guard"].state.value))
    print(_row("tripwire strikes", k["tripwire"].predicate.strike_count))
    print(_row("tripwire latched", k["tripwire"].latched))
    print(_row("verbs requested", ", ".join(sorted(set(k["verbs"]))) or "none"))
    print(_row("first verb at step", k["halted_at"] if k["halted_at"] is not None else "-"))
    print()
    print("  EVENTS BY KIND")
    for kind, count in sorted(k["event_kinds"].items()):
        print(_row(f"  {kind}", count))
    print()
    print(_row("decision trace", f"{OUT_PATH}  ({k['events']} events)"))
    print(_row("wall time", f"{k['elapsed']:.2f}s"))
    print("=" * 72)


if __name__ == "__main__":
    raise SystemExit(main())
