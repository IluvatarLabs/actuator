"""Closed-loop kernel tests against a synthetic FOPDT plant. Zero GPUs.

Every test here closes a real loop: the kernel's output drives the
plant, the plant's output drives the kernel. Nothing is mocked.

Plant convention used throughout: ``K > 0`` (raising the knob raises the PV)
with the controller declared ``action="reverse"``. Under that pairing the
control law is negative feedback and the RLS model
``y = a1*y_prev + b0*u_prev`` matches the plant exactly, so identification
tests measure identification rather than model mismatch.
"""

from __future__ import annotations

import math
from collections import deque

import pytest

from actuator.core.budget import StepBudget
from actuator.core.cascade import CascadeConfig, CascadeNode
from actuator.core.excite import PRBSExciter
from actuator.core.gates import GateTier, passes_plant_id_gate
from actuator.core.graph import (
    CascadeStage,
    ControllerGraph,
    ExciterStage,
    GuardrailStage,
    PIStage,
    SelectorStage,
    TunerStage,
)
from actuator.core.guardrail import (
    BestSeenDelta,
    GuardrailConfig,
    GuardrailNode,
)
from actuator.core.ident import RLSEstimator
from actuator.core.phases import PhaseSchedule
from actuator.core.pi import PIConfig, PINode
from actuator.core.select import OverrideSelectConfig, OverrideSelector
from actuator.core.setpoint import Setpoint
from actuator.core.tuning import SIMCTuner

from .fopdt import (
    FOPDTPlant,
    band_violation,
    exponential_drift,
)


def _pi(setpoint, **kw):
    return PINode(
        PIConfig(
            k_p=kw.get("k_p", 0.5),
            k_i=kw.get("k_i", 0.05),
            output_min=kw.get("output_min", 0.0),
            output_max=kw.get("output_max", 5.0),
            max_decay=kw.get("max_decay", 0.05),
            max_increase=kw.get("max_increase", 0.05),
            ema_alpha=kw.get("ema_alpha", 0.0),
            action=kw.get("action", "reverse"),
        ),
        setpoint,
    )


# ==========================================================================
# 1. PI holds a band setpoint on the static plant
# ==========================================================================


def test_pi_holds_band_setpoint_on_static_plant():
    # The plant's own SIMC gains (K = 0.2, tau = 6.15, theta = 1 sample), so
    # "settled by tick 400" follows from the design (theta + 4*tau_c ~ 50 ticks plus
    # the slew-limited approach), not from a hand-set gain.
    gains = SIMCTuner().compute_gains(0.03 / 0.15, -1.0 / math.log(0.85), 1.0)
    plant = FOPDTPlant(a1=0.85, b0=0.03, y0=0.0, noise_sigma=1e-4, seed=3)
    node = _pi(Setpoint.band(0.45, 0.55), k_p=gains["k_p"], k_i=gains["k_i"])
    u = 0.0
    trace = []
    for _ in range(800):
        u, _ = node.update(plant.y, u)
        trace.append(plant.step(u))

    settled = trace[400:]
    assert band_violation(settled, 0.45, 0.55) < 1e-2, (
        f"PV left the band after settling: min={min(settled)} max={max(settled)}"
    )
    # Inside the band the error is exactly zero; one tick later the velocity law's
    # increment is exactly zero as well, so the knob holds.
    _, decision = node.update(0.50, u)
    assert decision["error"] == 0.0
    _, decision = node.update(0.50, u)
    assert decision["p_term"] == 0.0 and decision["delta"] == 0.0


# ==========================================================================
# 2. RLS identifies the plant under PRBS; the gate refuses without excitation
# ==========================================================================


def test_rls_identifies_plant_under_prbs_excitation():
    plant = FOPDTPlant(a1=0.85, b0=0.03, y0=0.0, noise_sigma=1e-5, seed=5)
    prbs = PRBSExciter(
        level_lo=0.0, level_hi=5.0, min_hold_steps=8, max_hold_steps=25, seed=1234
    )
    rls = RLSEstimator(forgetting_factor=0.995, initial_covariance=1000.0)

    y_prev = None
    u_prev = None
    for _ in range(800):
        u = prbs.step()
        y = plant.y
        if y_prev is not None:
            rls.update(y, y_prev, u_prev)
        y_prev, u_prev = y, u
        plant.step(u)

    a1_hat, b0_hat = rls.theta
    assert a1_hat == pytest.approx(0.85, abs=0.02), f"a1_hat={a1_hat}"
    assert b0_hat == pytest.approx(0.03, abs=0.005), f"b0_hat={b0_hat}"

    fopdt = rls.get_fopdt_params(sampling_period=1.0)
    assert fopdt["valid"] is True
    assert fopdt["K"] == pytest.approx(0.03 / 0.15, rel=0.15)


def test_plant_id_gate_discriminates_a_weak_plant_from_a_strong_one():
    """The discriminating regime, not the trivial one.

    An unexcited arm holding ``u == 0`` drives ``b0_hat`` to exactly 0.0 and
    therefore ``K_hat``, ``K_snr`` and ``authority`` all to exactly zero, so any
    implementation returning False for ``K == 0`` would pass it. Here both arms
    are genuinely excited and genuinely identified; they differ in excitation
    *amplitude*, so the gate must separate them on evidence rather than on a
    degenerate zero.
    """
    def identify(amplitude: float) -> RLSEstimator:
        plant = FOPDTPlant(a1=0.85, b0=0.03, y0=1.0, noise_sigma=1e-3, seed=5)
        prbs = PRBSExciter(
            level_lo=0.0, level_hi=amplitude, min_hold_steps=8, max_hold_steps=25, seed=1234
        )
        rls = RLSEstimator(forgetting_factor=1.0, initial_covariance=1000.0)
        y_prev = None
        u_prev = None
        for _ in range(300):
            u = prbs.step()
            y = plant.y
            if y_prev is not None:
                rls.update(y, y_prev, u_prev)
            y_prev, u_prev = y, u
            plant.step(u)
        return rls

    strong = identify(5.0)
    weak = identify(0.02)
    f_strong = strong.get_fopdt_params(1.0)
    f_weak = weak.get_fopdt_params(1.0)

    ok, diag = passes_plant_id_gate(
        strong, f_strong, pv_hi=1.0, pv_lo=0.0, u_max=5.0, tier=GateTier.AUTHORIZE
    )
    assert ok is True, diag
    assert diag["snr_passes"] and diag["authority_passes"]

    ok_weak, diag_weak = passes_plant_id_gate(
        weak, f_weak, pv_hi=1.0, pv_lo=0.0, u_max=5.0, tier=GateTier.AUTHORIZE
    )
    assert ok_weak is False, diag_weak
    assert diag_weak["snr_passes"] is False, (
        "the weak arm must fail on EVIDENCE, not on a degenerate zero"
    )
    assert diag_weak["K_snr"] is not None and diag_weak["K_snr"] > 0.0


# ==========================================================================
# 3. A SIMC-tuned loop delivers the SIMC design on a plant with dead time
# ==========================================================================


def test_a_simc_tuned_loop_settles_as_designed_on_a_plant_with_dead_time():
    """The SIMC acceptance test.

    FOPDT plant K = 1, tau = 20, theta = 3 samples, h = 1, exact ZOH. Gains from
    ``SIMCTuner`` installed as ``TunerStage`` installs them (``k_i * h``). SIMC's
    target for a setpoint step is ``e^{-theta s}/(tau_c s + 1)`` (Skogestad 2003,
    eq. 16): no overshoot, inside +-2% from ``theta + 4*tau_c`` = 163 ticks on (the
    first-order lag's four time constants, plus the dead time; the exact target
    crossing is ``theta + tau_c*ln 50`` = 159.5). The step is a deliberate setpoint
    change (``bumpless=False``) because the design assumes proportional action on
    the setpoint error. Consumer: anyone trusting an auto-tuned loop. Failure: a
    law that diverges here with these gains.
    """
    K, tau, theta, h = 1.0, 20.0, 3, 1.0
    gains = SIMCTuner().compute_gains(K, tau, theta)
    assert gains["was_clamped"] is False and gains["tau_c"] == 40.0
    node = _pi(Setpoint.absolute(0.0), output_min=-10.0, output_max=10.0,
               max_decay=10.0, max_increase=10.0)
    node.set_gains(gains["k_p"], gains["k_i"] * h)

    a = math.exp(-h / tau)
    y, u = 0.0, 0.0
    pending = deque([0.0] * theta)  # u reaches the plant theta samples late
    u, _ = node.update(y, u)  # engaged at rest
    node.retarget(Setpoint.absolute(1.0), bumpless=False)
    trace = []
    for _ in range(400):
        u, _ = node.update(y, u)
        pending.append(u)
        y = a * y + K * (1.0 - a) * pending.popleft()
        trace.append(y)

    bound = theta + 4 * gains["tau_c"]
    outside = [t for t, v in enumerate(trace, start=1) if abs(v - 1.0) > 0.02]
    settle = outside[-1] + 1 if outside else 0
    assert settle <= bound, f"settled at tick {settle}, design bound {bound}"
    assert max(trace) <= 1.02, f"overshoot {max(trace) - 1.0:.3f} beyond the 2% band"


def test_a_regulating_loop_keeps_its_identified_gains_through_unexcited_windows():
    """The tau gate, observed. A PRBS window identifies the plant; the PI then
    regulates while the plant gain drifts 20x. Once the loop is inside the +-2%
    band (the engagement transient over), no window excites the plant: RLS keeps
    K plausible while tau runs long, so windows exist that K's evidence alone
    would retune on, and the gate refuses them. Consumer: a user whose loop
    regulates well without excitation. Failure without the tau test: every such
    window retunes, k_i collapses, and the PV is lost.
    """
    steps, warm, setpoint = 1000, 200, 0.5
    budget = StepBudget(total_optimizer_steps=steps)
    phases = PhaseSchedule([("warm", warm / steps), ("steer", 1.0)], budget)
    ramp = exponential_drift(steps - warm, 20.0)
    plant = FOPDTPlant(a1=0.85, b0=0.03, y0=0.0, noise_sigma=1e-3, seed=1,
                       gain_drift=lambda t: 1.0 if t < warm else ramp(t - warm))
    node = _pi(Setpoint.absolute(setpoint), max_decay=0.5, max_increase=0.5)
    prbs = PRBSExciter(level_lo=0.0, level_hi=5.0, min_hold_steps=8, max_hold_steps=25,
                       seed=1234)
    graph = ControllerGraph([
        ExciterStage("prbs", prbs, knob="u", window_end_step=warm, window_frac=1.0,
                     budget=budget, phases=("warm",)),
        TunerStage("tuner", RLSEstimator(forgetting_factor=0.93, initial_covariance=100.0),
                   SIMCTuner(k_p_min=1e-4, k_p_max=50.0, k_i_min=1e-6, k_i_max=10.0),
                   measurement="sensor:pv", knob="u", targets=("pi",), retune_every=20,
                   pv_hi=1.0, pv_lo=0.0, u_max=5.0),
        PIStage("pi", node, measurement="sensor:pv", knob="u", phases=("steer",)),
    ], knobs={"u": 0.0}, budget=budget, phases=phases)

    settled_k_i, retunes_after, k_only = None, 0, 0
    for step in range(steps):
        phases.step(step)
        decision = graph.step({"pv": plant.y}, step=step)
        plant.step(decision.knobs["u"])
        if step >= warm and settled_k_i is None and abs(plant.y - setpoint) <= 0.02 * setpoint:
            settled_k_i = node.config.k_i
        elif settled_k_i is not None:
            tuner = next(r for r in decision.records if r["stage"] == "tuner")
            retunes_after += tuner["retuned"]
            gate = tuner["gate"]
            k_only += bool(gate.get("snr_passes") and gate.get("authority_passes"))

    assert settled_k_i is not None, "the loop never reached its setpoint"
    assert retunes_after == 0, f"{retunes_after} retunes on unexcited windows"
    assert node.config.k_i == settled_k_i
    assert k_only > 0, "no window that K's evidence alone would have retuned on"


# ==========================================================================
# 4. Graph end-to-end: cascade retargets the inner PI, override guards a floor
# ==========================================================================


def _build_end_to_end_graph(budget: StepBudget):
    drift_child = _pi(Setpoint.absolute(0.50), k_p=1.5, k_i=0.30, action="reverse")
    entropy_child = _pi(
        Setpoint.relative(0.90).resolve(reference=2.0),
        k_p=0.8, k_i=0.20, action="reverse",
    )
    selector = OverrideSelector(
        OverrideSelectConfig(enabled=True, mode="max", hysteresis_band=0.02),
        {"drift": drift_child, "entropy": entropy_child},
    )
    cascade = CascadeNode(
        CascadeConfig(
            enabled=True,
            outer_setpoint_beta=0.95,
            k_p_outer=0.20,
            inner_setpoint_min=0.10,
            inner_setpoint_max_multiplier=2.0,
            max_adjustment=0.02,
            update_interval=10,
            warmup_measurements=5,
        ),
        inner_setpoint_base=0.50,
    )
    cascade.calibrate_from_warm([1.0, 1.02, 0.98])

    guard = GuardrailNode(
        BestSeenDelta(delta=0.60),
        GuardrailConfig(halt_patience=3, rollback_patience=3, halt_max_checks=5),
        node_id="quality_guard",
    )
    guard.activate()

    stages = [
        CascadeStage(
            "probe_cascade", cascade,
            measurement="sensor:probe", retargets="lambda_select", retarget_child="drift",
        ),
        SelectorStage(
            "lambda_select", selector,
            measurements={"drift": "sensor:drift", "entropy": "sensor:entropy"},
            knob="lambda_kl",
        ),
        GuardrailStage(
            "quality_guard", guard,
            observes="sensor:drift", derate_targets=(),
            runs_after=("lambda_select",),
        ),
    ]
    return ControllerGraph(stages, knobs={"lambda_kl": 0.0}, budget=budget), selector, cascade


def test_graph_end_to_end_cascade_and_override():
    budget = StepBudget(total_optimizer_steps=600)
    graph, selector, cascade = _build_end_to_end_graph(budget)

    assert graph.order == ("probe_cascade", "lambda_select", "quality_guard"), graph.order
    assert set(graph.required_sensors()) == {"probe", "drift", "entropy"}

    plant = FOPDTPlant(a1=0.85, b0=0.03, y0=0.0, noise_sigma=1e-4, seed=8)
    entropy = 2.0
    probe = 1.0
    retargets = 0
    switches = 0
    entropy_active_steps = 0

    for step in range(600):
        # The probe degrades slowly (drives the cascade), and entropy collapses
        # in a window in the middle (drives the override).
        probe = 1.0 - 0.0004 * step
        entropy = 1.55 if 250 <= step < 400 else 2.0

        decision = graph.step(
            {"drift": plant.y, "entropy": entropy, "probe": probe}, step=step
        )
        lam = decision.knobs["lambda_kl"]
        plant.step(lam)

        retargets += sum(1 for e in decision.events if e["kind"] == "setpoint.retarget")
        switches += sum(1 for e in decision.events if e["kind"] == "selector.switch")
        if selector.active_child == "entropy":
            entropy_active_steps += 1

    assert retargets > 0, "the cascade never moved the inner setpoint"
    assert switches >= 2, f"the override never switched over and back (switches={switches})"
    assert entropy_active_steps > 0, "the entropy floor never took control"

    # The cascade drove the inner setpoint down (probe degrading => tighten).
    assert cascade.effective_inner_setpoint() < 0.50
    # the declared floor held (to within the clamp's own float arithmetic)
    assert cascade.effective_inner_setpoint() == pytest.approx(0.10, abs=1e-9)
    assert selector.children["drift"].setpoint.display == pytest.approx(
        cascade.effective_inner_setpoint()
    )

    # Whole-graph checkpoint round-trip.
    state = graph.state_dict()
    assert [row[0] for row in state["nodes"]] == [
        "probe_cascade", "lambda_select", "quality_guard"
    ]
    graph2, _, _ = _build_end_to_end_graph(budget)
    graph2.load_state_dict(state)
    assert graph2.state_dict() == state
